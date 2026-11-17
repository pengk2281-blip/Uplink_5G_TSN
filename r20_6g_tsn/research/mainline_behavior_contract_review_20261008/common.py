from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'r20_6g_tsn'
OUT = BASE / 'artifacts/mainline_behavior_contract_review_20261008'
CONFIG = BASE / 'configs/mainline_behavior_contract_review_20261008.json'
PROTO = BASE / 'docs/MAINLINE_BEHAVIOR_CONTRACT_REVIEW_20261008_PROTOCOL.md'
PARENT = BASE / 'artifacts/mainline_guidance_pool_check_20261008'
BOUND = BASE / 'artifacts/mainline_boundary_attribution_v1'
SORT = BASE / 'artifacts/mainline_sorting_audit_v1_1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def write_rows(name, data):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for row in data:
            f.write((json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode())


def choose(z, m):
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    if not legal:
        raise ValueError('empty legal domain')
    if len(z) != 9 or not all(np.isfinite(z[j]) if j in legal else np.isneginf(z[j]) for j in range(9)):
        raise ValueError('invalid masked logits')
    top = max(z[j] for j in legal)
    return min((j for j in legal if z[j] == top), key=lambda j: (m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))


def state(z, m):
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    a = choose(z, m)
    g = [F(v) for v in m['guidance']]
    best = max(g[j] for j in legal)
    optimal = [j for j in legal if g[j] == best]
    nonoptimal = [j for j in legal if g[j] != best]
    regret = [best - g[j] for j in legal]
    zz = np.asarray([z[j] for j in legal])
    weights = np.exp(zz - np.max(zz))
    probability = weights / np.sum(weights)
    high = [r > F(1, 20) for r in regret]
    expected = float(np.dot(probability, [float(r) for r in regret]))
    mass = float(np.sum(probability[high])) if any(high) else 0.
    gap = float(max(z[j] for j in optimal) - max(z[j] for j in nonoptimal)) if nonoptimal else None
    return dict(action=a, regret=str(best - g[a]), optimal=optimal, boundary_gap=gap,
                error_exact_tie=best != g[a] and gap == 0., expected_regret=expected,
                high_regret_probability=mass, single_legal=len(legal) == 1,
                all_legal_G_tied=not nonoptimal)


def relative_logits_equal(a, b, legal):
    base = legal[0]
    return all(F(float(a[j])) - F(float(a[base])) == F(float(b[j])) - F(float(b[base])) for j in legal)


def resolution(before, after, identity, cfg):
    delta = after - before
    tol = cfg['absolute'] + cfg['relative'] * max(abs(before), abs(after))
    label = 'unchanged_identity' if identity else 'increase' if delta > tol else 'decrease' if delta < -tol else 'numerically_unresolved'
    return dict(before=before, after=after, delta=delta, resolution=tol, direction=label,
                raw_sign='positive' if delta > 0 else 'negative' if delta < 0 else 'zero')


def compare(old, new, m, pairs, cfg):
    b = state(old, m)
    a = state(new, m)
    rb, ra = F(b['regret']), F(a['regret'])
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    relative_same = relative_logits_equal(old, new, legal)
    g = [F(v) for v in m['guidance']]
    high = [g[m['target']] - g[j] > F(1, 20) for j in legal]
    e = resolution(b['expected_regret'], a['expected_regret'], relative_same or b['all_legal_G_tied'], cfg)
    p = resolution(b['high_regret_probability'], a['high_regret_probability'], relative_same or not any(high) or all(high), cfg)
    declines = sum(float((new[t] - new[c]) - (old[t] - old[c])) < -1e-10 for t, c in pairs)
    flags = dict(action_changed=b['action'] != a['action'], correct_before=rb == 0, error_before=rb > 0,
                 correct_after=ra == 0, new_error=rb == 0 and ra > 0,
                 corrected=rb > 0 and ra == 0, regret_increased=ra > rb, regret_decreased=ra < rb,
                 expected_increased=e['direction'] == 'increase', expected_decreased=e['direction'] == 'decrease',
                 expected_unresolved=e['direction'] == 'numerically_unresolved',
                 high_probability_increased=p['direction'] == 'increase', high_probability_decreased=p['direction'] == 'decrease',
                 high_probability_unresolved=p['direction'] == 'numerically_unresolved',
                 margin_declined=declines > 0, margin_declined_action_unchanged=declines > 0 and b['action'] == a['action'],
                 action_unchanged_expected_increased=b['action'] == a['action'] and e['direction'] == 'increase',
                 action_unchanged_high_probability_increased=b['action'] == a['action'] and p['direction'] == 'increase',
                 margin_declined_expected_increased=declines > 0 and e['direction'] == 'increase',
                 margin_declined_high_probability_increased=declines > 0 and p['direction'] == 'increase',
                 mask_error=not m['mask'][a['action']], H_error=not m['h_mask'][a['action']],
                 last_error=bool(m['last']) and not m['h_mask'][a['action']],
                 retry_error=bool(m['retry']) and not m['h_mask'][a['action']])
    return dict(before=b, after=a, expected=e, high_probability=p, protected_margin_declines=declines, flags=flags)


def groups(records, view):
    answer = {}
    for r in records:
        result = r['views'][view]
        for key in ('all', 'config:' + r['config'], 'critical:' + str(r['critical']), 'region:' + r['region'],
                    'legal:' + ('single' if r['legal_candidates'] == 1 else 'multiple'),
                    'config:' + r['config'] + '|legal:' + ('single' if r['legal_candidates'] == 1 else 'multiple')):
            q = answer.setdefault(key, dict(states=0, counts=Counter(), protected_margin_declines=0,
                                           original_error_G_sum='0', after_entry_error_G_sum='0'))
            q['states'] += 1
            q['counts'].update({k: int(v) for k, v in result['flags'].items()})
            q['protected_margin_declines'] += result['protected_margin_declines']
            if result['flags']['error_before']:
                q['original_error_G_sum'] = str(F(q['original_error_G_sum']) + F(result['before']['regret']))
                q['after_entry_error_G_sum'] = str(F(q['after_entry_error_G_sum']) + F(result['after']['regret']))
    for q in answer.values():
        q['counts'] = dict(q['counts'])
        q['state_error_ratio'] = q['counts']['error_before'] / q['states'] if q['states'] else None
    return answer


def load_metadata():
    inp = rows(SORT / 'inputs.jsonl.gz')
    pairs = read(BASE / 'artifacts/innovation_guard_feasibility/pairs.json')
    assert len(inp) == 7680 and len(pairs) == 2996
    index = {(m['config'], m['record_index']): i for i, m in enumerate(inp)}
    assert len(index) == len(inp)
    bystate = [[] for _ in inp]
    for p in pairs:
        assert len(p['occurrences']) == 1
        o = p['occurrences'][0]
        i = index[o['config'], o['record_index']]
        m = inp[i]
        t, c = p['target'], p['competitor']
        assert t == m['target'] and m['mask'][t] and m['mask'][c]
        assert F(m['guidance'][t]) - F(m['guidance'][c]) == F(o['gap']) > F(1, 20)
        bystate[i].append((t, c))
    for i, m in enumerate(inp):
        assert m['global_index'] == i
        legal = [j for j, ok in enumerate(m['mask']) if ok]
        assert legal and all(m['h_mask'][j] for j in legal)
        gg = [F(v) for v in m['guidance']]
        assert gg[m['target']] == max(gg[j] for j in legal)
        for j, score in enumerate(gg):
            reconstructed = F(0)
            for debt, dx, du in zip(m['exact_debt'], m['delta_X'][j], m['delta_U'][j]):
                reconstructed += F(debt['Z']) * F(dx)
                if debt['Y'] is not None:
                    reconstructed -= F(debt['Y']) * F(du) / debt['period']**2
            assert reconstructed == score
    return inp, bystate
