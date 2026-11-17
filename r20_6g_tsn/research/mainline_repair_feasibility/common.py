import gzip
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
SOURCE = ROOT / 'artifacts/mainline_pair_direction_v1'
BOUNDARY = ROOT / 'artifacts/mainline_boundary_attribution_v1'
OUT = ROOT / 'artifacts/mainline_repair_feasibility_v1'
CONFIG = ROOT / 'configs/mainline_repair_feasibility_v1.json'
PROTOCOL = ROOT / 'docs/MAINLINE_REPAIR_FEASIBILITY_PROTOCOL.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    path = OUT / name; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False); f.write('\n')


def save(name, **arrays):
    path = OUT / name; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)


def read_rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def write_rows(name, records):
    path = OUT / name; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8') + b'\n')


def check_bindings():
    entry = read(OUT / 'entry.json')
    bad = [p for p,h in entry['bindings'].items() if sha(REPO/p) != h]
    bad += [p for p,h in entry['external'].items() if sha(Path(p)) != h]
    assert not bad, bad


def error_reason(margin, before_choice, competitor):
    if margin < 0:
        return 'negative_margin'
    if margin == 0 and before_choice == competitor:
        return 'wrong_exact_tie'
    return None


def load_cell(cell):
    old = read(BOUNDARY / f'cells/{cell}.json')
    pos = read(SOURCE / f'cells/{cell}.json')['position']
    J = np.load(SOURCE / f'jacobians/{pos}.npy', allow_pickle=False)
    with np.load(BOUNDARY / f'bundles/{cell}.npz', allow_pickle=False) as z:
        g = z['g_total']; delta = z['delta_predicted']
    records = read_rows(SOURCE / f'rows/{cell}.jsonl.gz')
    assert J.shape == (2996, 2305) and len(records) == 2996
    for i,r in enumerate(records):
        assert r['pair_index'] == i and r['cell'] == cell
    reasons = [error_reason(r['margin_before'], r['before_choice'], r['competitor_index']) for r in records]
    E = np.array([v is not None for v in reasons], dtype=bool)
    return J,g,delta,records,E,reasons,old,pos


def exact_opposite(J, E):
    # Signed zero is canonicalized, without rounding any nonzero coefficient.
    table = {}
    for i,row in enumerate(J):
        positive = np.array(row, dtype=np.float64, copy=True); positive[positive == 0] = 0.
        negative = -positive; negative[negative == 0] = 0.
        key = hashlib.sha256(negative.tobytes()).digest()
        for j in table.get(key, ()):
            if (E[i] or E[j]) and np.any(row) and np.array_equal(row, -J[j]):
                return [int(j), int(i)]
        table.setdefault(hashlib.sha256(positive.tobytes()).digest(), []).append(i)
    return None


def active_columns(J, g):
    return np.flatnonzero(np.any(J != 0., axis=0) | (g != 0.))


def primal_metrics(J, g, E, d, config):
    norms = np.linalg.norm(J, axis=1); jd = J @ d; gd = float(g @ d)
    normalized = np.divide(jd, norms, out=np.zeros_like(jd), where=norms != 0.)
    dn = float(np.linalg.norm(d)); gn = float(np.linalg.norm(g))
    gt = gd/gn if gn else 0.
    e_min = float(np.min(normalized[E])) if np.any(E) else None
    rho = e_min/dn if e_min is not None and dn else None
    tolerance = config['engineering_tolerance']['absolute']
    feasible = bool(np.isfinite(d).all() and np.min(normalized) >= -tolerance and
                    (e_min is None or e_min >= 1-tolerance) and gt <= tolerance)
    resolved = feasible and (not np.any(E) or (rho is not None and rho > config['positive_rho_numerically_unresolved_at_or_below']))
    return dict(numerically_feasible=feasible, positive_rho_resolved=bool(resolved),
        min_normalized_protection=float(np.min(normalized)), min_normalized_error=e_min,
        original_objective_dot=gd, normalized_objective_dot=gt, point_norm=dn, rho_point_estimate=rho), jd


def exact_null(J, g, y, eta):
    support = np.flatnonzero(y)
    factors = {int(i):Fraction.from_float(float(y[i])) for i in support}
    qeta = Fraction.from_float(float(eta))
    for col in range(J.shape[1]):
        value = sum((factors[int(i)]*Fraction.from_float(float(J[i,col])) for i in support), Fraction(0))
        value -= qeta*Fraction.from_float(float(g[col]))
        if value:
            return dict(exact_zero=False, first_nonzero_column=col, first_exact_residual=str(value), support=len(support))
    return dict(exact_zero=True, first_nonzero_column=None, first_exact_residual=None, support=len(support))


def dual_metrics(J, g, E, raw_y, raw_eta):
    y = np.maximum(raw_y, 0.); eta = max(float(raw_eta), 0.)
    norms = np.linalg.norm(J, axis=1); S = float(y[E] @ norms[E])
    residual = J.T @ y - eta*g
    magnitude = np.abs(J).T @ y + eta*np.abs(g)
    eps = np.finfo(np.float64).eps; tiny = np.nextafter(0., 1.)
    gamma = ((len(y)+4)*eps)/(1-(len(y)+4)*eps)
    # A conservative dot-product and norm error enclosure, rounded outward.
    errors = np.nextafter(gamma*magnitude/(1-gamma)/(1-4*eps) + (len(y)+4)*tiny, np.inf)
    enclosed = np.nextafter(np.abs(residual)+errors, np.inf)
    norm_gamma = ((J.shape[1]+4)*eps)/(1-(J.shape[1]+4)*eps)
    norm_bound = math.nextafter(float(np.linalg.norm(enclosed))/(1-norm_gamma), math.inf)
    sum_gamma = ((len(y)+J.shape[1]+8)*eps)/(1-(len(y)+J.shape[1]+8)*eps)
    lower_S = math.nextafter(S*(1-sum_gamma) - (len(y)+4)*tiny, -math.inf)
    upper = math.nextafter(norm_bound/lower_S, math.inf) if lower_S > 0 else None
    null = exact_null(J, g, y, eta) if S > 0 else None
    return dict(nonnegative_after_fixed_sanitation=True, negative_raw_weight_count=int(np.count_nonzero(raw_y<0)),
        negative_raw_eta=bool(raw_eta<0), error_weighted_norm_sum=S, error_weighted_norm_lower=lower_S,
        residual_norm=float(np.linalg.norm(residual)), conservative_rho_upper_bound=upper,
        exact_null=null, exact_infeasible=bool(S > 0 and null and null['exact_zero']),
        upper_bound_applies_to_cached_float_linear_system=True), y, eta


def aggregate(records):
    result = {}
    for r in records:
        for key in ('all','config:'+r['config'],'critical:'+str(r['critical']),'region:'+r['region'],
                    'error_reason:'+str(r['error_reason'])):
            q = result.setdefault(key, dict(pairs=0, errors=0, exact_conflict_member=0))
            q['pairs'] += 1; q['errors'] += int(r['in_E']); q['exact_conflict_member'] += int(r['exact_conflict_member'])
    return result
