import gzip
import hashlib
import json
from pathlib import Path
from fractions import Fraction as F
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
OUT = ROOT / 'artifacts/mainline_pair_direction_v1'
PARENT = ROOT / 'artifacts/mainline_boundary_attribution_v1'
SORT = ROOT / 'artifacts/mainline_sorting_audit_v1_1'
CONFIG = ROOT / 'configs/mainline_pair_direction_v1.json'
PROTOCOL = ROOT / 'docs/MAINLINE_PAIR_DIRECTION_PROTOCOL.md'
PAIR_PATH = ROOT / 'artifacts/innovation_guard_feasibility/pairs.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def write_rows(name, rows):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for row in rows:
            f.write(canonical(row) + b'\n')


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def integrity():
    entry = read(OUT / 'entry.json')
    bad = [p for p, h in entry['bindings'].items() if sha(REPO / p) != h]
    bad += [p for p, h in entry['external'].items() if sha(Path(p)) != h]
    assert not bad, bad


def bound_inputs():
    from ..mainline_sorting_audit_v1_1.common import teacher_data
    config = read(CONFIG)
    data = teacher_data()
    inp = rows(SORT / 'inputs.jsonl.gz')
    assert len(inp) == len(data['demos']) == 7680
    index = {}
    for i, (r, d) in enumerate(zip(inp, data['demos'])):
        assert r['global_index'] == i
        assert r['features'] == d['features'] and r['weight'] == d['weight']
        assert r['mask'] == list(d['mask']) and r['target'] == d['target']
        assert r['input_hash'] == hashlib.sha256(canonical(d)).hexdigest()
        index[r['config'], r['record_index']] = i
    pairs = read(PAIR_PATH)
    assert len(pairs) == config['expected_pairs']
    assert sum(len(p['occurrences']) for p in pairs) == config['expected_occurrences']
    for pair in pairs:
        rep = pair['representative']
        s = inp[index[rep['config'], rep['record_index']]]
        t, c = pair['target'], pair['competitor']
        assert t == s['target'] and s['mask'][t] and s['mask'][c] and t != c
        for occ in pair['occurrences']:
            r = inp[index[occ['config'], occ['record_index']]]
            assert r['features'] == s['features'] and r['mask'] == s['mask'] and r['target'] == t
            gap = F(r['guidance'][t]) - F(r['guidance'][c])
            assert gap == F(occ['gap']) and gap > F(config['high_regret_threshold'])
    return inp, data, pairs, index


ARRAY_NAMES = ('theta_before', 'moment_m_before', 'moment_v_before', 'moment_m_predicted',
               'moment_v_predicted', 'delta_predicted', 'g_ppo', 'g_own', 'g_static_a',
               'g_static_b', 'g_total', 'logits_before', 'logits_after')


def bundle(cell):
    with np.load(PARENT / f'bundles/{cell}.npz', allow_pickle=False) as z:
        return {k: z[k] for k in ARRAY_NAMES}


def direction(v, config):
    if abs(v) <= config['engineering_tolerance']['absolute']:
        return 'unresolved'
    return 'positive' if v > 0 else 'negative'


def exact_sign(v):
    return 'positive' if v > 0 else 'negative' if v < 0 else 'zero'


def choice(z, meta):
    legal = [j for j, ok in enumerate(meta['mask']) if ok]
    assert all(np.isfinite(z[j]) if j in legal else np.isneginf(z[j]) for j in range(9))
    top = max(z[j] for j in legal)
    return min((j for j in legal if z[j] == top),
               key=lambda j: (meta['deadlines'].get(meta['actions'][j], 10**30), meta['actions'][j]))


def weighted(a, old):
    if old['variant'] == 'B4':
        guide = old['lambda_guide'] * .5 * (a['g_own'] + a['g_static_a'])
        ppo = a['g_ppo']
    elif old['variant'] == 'B5':
        guide = .5 * (a['g_static_a'] + a['g_static_b'])
        ppo = np.zeros_like(guide)
    else:
        guide = .5 * (a['g_own'] + a['g_static_a'])
        ppo = np.zeros_like(guide)
    return guide, ppo


def adam(a, old, config):
    c = config['adam']; b1, b2 = c['beta1'], c['beta2']; step = old['original_update']
    g = a['g_total'] * old['clip_scale']
    m = b1 * a['moment_m_before'] + (1 - b1) * g
    v = b2 * a['moment_v_before'] + (1 - b2) * g * g
    d = np.sqrt(v / (1 - b2 ** step)) + c['eps']
    k = c['lr'] / (1 - b1 ** step)
    history = -k * b1 * a['moment_m_before'] / d
    current = -k * (1 - b1) * g / d
    delta = -k * m / d
    tol = config['engineering_tolerance']
    for x, y in ((m, a['moment_m_predicted']), (v, a['moment_v_predicted']),
                 (delta, a['delta_predicted']), (history + current, delta)):
        assert np.allclose(x, y, atol=tol['absolute'], rtol=tol['relative'])
    return history, current


def summary(values):
    out = {}
    for r in values:
        for key in ('all', 'config:' + r['config'], 'critical:' + str(r['critical']),
                    'region:' + r['region'], 'selected_after:' + str(r['competitor_selected_after']),
                    'regret:' + r['regret_change'], 'zero_J:' + str(r['zero_J'])):
            q = out.setdefault(key, dict(pairs=0, counts={}, cross={}))
            q['pairs'] += 1
            for name, flag in r['flags'].items():
                q['counts'][name] = q['counts'].get(name, 0) + int(flag)
            cross = '|'.join(r['directions'][k] for k in ('raw_total', 'raw_guide', 'adam', 'finite'))
            q['cross'][cross] = q['cross'].get(cross, 0) + 1
    return out


def design_checks():
    c = read(CONFIG)
    assert direction(0., c) == 'unresolved' and exact_sign(-1e-12) == 'negative'
    assert direction(-1e-12, c) == 'unresolved' and direction(-1e-4, c) == 'negative'
    # Coordinates can preserve global descent and reverse a particular pair.
    J = np.array([1., -2.]); gradient = np.array([-3., -1.])
    descent = -gradient; scaled = descent / np.abs(gradient)
    assert J @ descent > 0 and J @ scaled < 0 and gradient @ scaled < 0
    # Fixed Adam denominator makes only the historical/current split additive.
    m = np.array([1., -2.]); g = np.array([-.5, .25]); d = np.array([2., 3.])
    assert np.allclose(-(.9 * m + .1 * g) / d, -.9 * m / d - .1 * g / d)
    # Pooling includes present illegal candidates; legality is only the output mask.
    features = np.array([[1., 2.], [7., 4.], [0., 0.]])
    present = np.array([True, True, False]); legal = np.array([True, False, False])
    assert np.array_equal(features[present].mean(0), [4., 3.])
    assert not np.array_equal(features[present].mean(0), features[legal].mean(0))
    return dict(passed=True, near_zero_reporting=True, actual_coordinate_flip_counterexample=True,
                fixed_denominator_split=True, present_not_legal_pool=True,
                synthetic_only=True, original_policy_forwards=0, gradients=0)
