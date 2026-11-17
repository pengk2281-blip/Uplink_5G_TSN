import gzip
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path
from fractions import Fraction as F
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
OUT = ROOT / 'artifacts/mainline_sorting_audit_v1_1'
PARENT = ROOT / 'artifacts/mainline_boundary_attribution_v1'
CONFIG = ROOT / 'configs/mainline_sorting_audit_v1_1.json'
PROTOCOL = ROOT / 'docs/MAINLINE_SORTING_AUDIT_PROTOCOL.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def read_rows(name):
    with gzip.open(OUT / name, 'rt', encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


class PlainNumbers(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError('Non-numerical teacher dataset')

    def persistent_load(self, pid):
        raise ValueError('Tensor storage is not authorized here')


def teacher_data():
    with zipfile.ZipFile(ROOT / 'artifacts/stage8c4n/teacher_data.pt') as archive:
        names = [n for n in archive.namelist() if n.endswith('/data.pkl')]
        assert len(names) == 1
        data = PlainNumbers(io.BytesIO(archive.read(names[0]))).load()
    assert data['config_sha'] == sha(ROOT / 'configs/stage8c4n.json')
    return data


def check_bindings():
    entry = read(OUT / 'entry.json')
    bad = [p for p, h in entry['bindings'].items() if sha(REPO / p) != h]
    bad += [p for p, h in entry['external'].items() if sha(Path(p)) != h]
    assert not bad, bad


def inputs():
    config = read(CONFIG)
    data = teacher_data()
    assert list(data['perconfig']) == config['train_configs']
    state = []
    for sid in config['train_configs']:
        name = sid.split('/')[-1]
        meta = read(ROOT / f'artifacts/innovation_behavior_risk/metadata/{name}.json')['rows']
        scores = read(ROOT / f'artifacts/innovation_guard_feasibility/scores/{name}.json')
        sym_data = read(ROOT / f'artifacts/innovation_symmetry_audit/configs/{name}.json')
        sym = sym_data['roots']
        core_roots = {p['root'] for p in sym_data['policy_choices'] if p['positive_regret']}
        roots = {r['record_index']: r for r in sym}
        flowids = sorted({a.split('/')[-2] for m in meta for a in m['actions'] if a != 'idle'})
        assert len(meta) == len(scores) == len(data['perconfig'][sid]) == 2560
        for i, (m, s, demo) in enumerate(zip(meta, scores, data['perconfig'][sid])):
            assert m['record_index'] == s['index'] == i and m['config'] == sid
            assert m['input_hash'] == hashlib.sha256(canonical(demo)).hexdigest()
            assert list(demo['mask']) == m['mask'] == s['mask'] and demo['target'] == m['target'] == s['target']
            assert m['region'] == s['region'] and m['guidance'] == s['guidance']
            assert len(flowids) == len(s['debt'])
            assert len(s['delta_X']) == len(s['delta_U']) == len(m['actions'])
            assert all(len(v) == len(flowids) for v in s['delta_X'] + s['delta_U'])
            terms = []
            for j, (xs, us) in enumerate(zip(s['delta_X'], s['delta_U'])):
                z = [F(v['Z']) * F(x) for v, x in zip(s['debt'], xs)]
                y = [(-F(v['Y']) * F(u) / v['period']**2 if v['Y'] is not None else F(0))
                     for v, u in zip(s['debt'], us)]
                assert sum(z + y, F(0)) == F(m['guidance'][j])
                terms.append((z, y))
            legal = [j for j, ok in enumerate(m['mask']) if ok]
            best = min(legal, key=lambda j: (-F(m['guidance'][j]),
                       m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))
            assert best == m['target']
            root = roots.get(i)
            if root:
                assert root['flow_ids'] == flowids and root['guidance'] == m['guidance']
                assert root['delta_X'] == s['delta_X'] and root['delta_U'] == s['delta_U']
                assert root['feature_rows'] == demo['features']
            state.append(dict(meta=m, score=s, demo=demo, flowids=flowids, terms=terms, root=root,
                              is_core=root is not None and root['root'] in core_roots))
    assert data['demos'] == [s['demo'] for s in state] and len(state) == 7680
    return config, data, state


def choice(logits, m):
    n = len(m['actions'])
    assert len(logits) == 9 and all(np.isneginf(logits[j]) for j in range(n, 9))
    assert all(np.isfinite(logits[j]) if ok else np.isneginf(logits[j])
               for j, ok in enumerate(m['mask']))
    top = max(logits[:n])
    winners = [j for j in range(n) if logits[j] == top]
    return min(winners, key=lambda j: (m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))


def ce_prob(logits, target, weight):
    centered = logits - max(logits)
    logden = float(np.log(np.exp(centered).sum()))
    ce = float((logden - centered[target]) * weight)
    probability = float(np.exp(centered[target] - logden))
    return ce, probability


def ce_direction(delta, config):
    if abs(delta) <= config['engineering_tolerance']['absolute']:
        return 'numerically_unresolved'
    return 'decrease' if delta < 0 else 'increase'


def row_metrics(cell, i, before, after, state, config):
    m, demo = state['meta'], state['demo']
    b, a, t = choice(before, m), choice(after, m), m['target']
    g = [F(v) for v in m['guidance']]
    rb, ra = g[t] - g[b], g[t] - g[a]
    cb, pb = ce_prob(before, t, demo['weight'])
    ca, pa = ce_prob(after, t, demo['weight'])
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    peers = [j for j in legal if demo['features'][j] == demo['features'][t]]
    optimal = [j for j in legal if g[j] == g[t]]
    oldterms, newterms = {}, {}
    for dest, index, expected in ((oldterms, b, rb), (newterms, a, ra)):
        tz, ty = state['terms'][t]
        az, ay = state['terms'][index]
        for k, fid in enumerate(state['flowids']):
            dest[fid] = {'Z_X': str(tz[k] - az[k]), 'Y_U': str(ty[k] - ay[k])}
        assert sum((F(x['Z_X']) + F(x['Y_U']) for x in dest.values()), F(0)) == expected
    def flow(j):
        return m['actions'][j].split('/')[-2] if m['actions'][j] != 'idle' else 'idle'
    root = state['root']
    return dict(cell=cell, global_index=i, config=m['config'], record_index=m['record_index'],
        input_hash=m['input_hash'], tick=m['tick'], before_index=b, after_index=a, teacher_index=t,
        before_action=m['actions'][b], after_action=m['actions'][a], teacher_action=m['actions'][t],
        before_flow=flow(b), after_flow=flow(a), teacher_flow=flow(t),
        teacher_optimal_indices=optimal, feature_peer_indices=peers,
        regret_before=str(rb), regret_after=str(ra), regret_delta=str(ra-rb),
        regret_change='increase' if ra > rb else 'decrease' if ra < rb else 'unchanged',
        regret_terms_before=oldterms, regret_terms_after=newterms,
        changed=b != a, zero_to_positive=rb == 0 and ra > 0, positive_to_zero=rb > 0 and ra == 0,
        high_enter=rb <= F(config['high_regret_threshold']) < ra,
        high_exit=ra <= F(config['high_regret_threshold']) < rb,
        mask_error=not m['mask'][a], H_error=not m['h_mask'][a],
        last_error=m['last'] and not m['h_mask'][a], retry_error=m['retry'] and not m['h_mask'][a],
        dominance_error=m['dominance'] is not None and a != m['dominance'],
        point_before=b == t, point_after=a == t, optimal_before=rb == 0, optimal_after=ra == 0,
        multiplicity='single' if len(legal) == 1 else 'multiple', critical=m['critical'], region=m['region'],
        last=m['last'], retry=m['retry'], teacher_multiple_optima=len(optimal) > 1,
        CE_before=cb, CE_after=ca, CE_delta=ca-cb, CE_direction=ce_direction(ca-cb, config),
        CE_raw_direction='decrease' if ca < cb else 'increase' if ca > cb else 'unchanged',
        teacher_probability_before=pb, teacher_probability_after=pa,
        teacher_strict_superiors_before=sum(int(before[j] > before[t]) for j in legal),
        teacher_strict_superiors_after=sum(int(after[j] > after[t]) for j in legal),
        teacher_logit_peers_before=sum(int(before[j] == before[t]) for j in legal),
        teacher_logit_peers_after=sum(int(after[j] == after[t]) for j in legal),
        all_legal_tied_before=all(before[j] == before[t] for j in legal),
        teacher_to_after_margin_before=float(before[t]-before[a]),
        teacher_to_after_margin_after=float(after[t]-after[a]),
        original_E2_root=root is not None,
        original_E2_core=state.get('is_core', False),
        inside_feature_class_before=b in peers, inside_feature_class_after=a in peers,
        teacher_after_features_identical=demo['features'][t] == demo['features'][a])


def group_keys(r):
    return ('all', 'config:'+r['config'], 'multiplicity:'+r['multiplicity'],
            'config:'+r['config']+'|'+r['multiplicity'], 'critical:'+str(r['critical']),
            'region:'+r['region'], 'last:'+str(r['last']), 'retry:'+str(r['retry']),
            'teacher_multiple_optima:'+str(r['teacher_multiple_optima']),
            'behavior:'+r['regret_change'], 'CE:'+r['CE_direction'],
            'E2_core:'+str(r['original_E2_core']), 'flow:'+r['before_flow']+'->'+r['after_flow'])


EVENTS = ('changed', 'zero_to_positive', 'positive_to_zero', 'high_enter', 'high_exit',
          'mask_error', 'H_error', 'last_error', 'retry_error', 'dominance_error',
          'point_before', 'point_after', 'optimal_before', 'optimal_after',
          'teacher_multiple_optima', 'all_legal_tied_before', 'teacher_after_features_identical')


def aggregate(rows):
    groups = {}
    for r in rows:
        for key in group_keys(r):
            q = groups.setdefault(key, dict(states=0, counts={k:0 for k in EVENTS}, cross={},
                regret_before=F(0), regret_after=F(0), regret_max_after=F(0), CE_before=0., CE_after=0.,
                CE_delta=0., CE_decline_contribution=0., CE_rise_contribution=0.))
            q['states'] += 1
            for k in EVENTS:
                q['counts'][k] += int(r[k])
            for k in ('increase', 'decrease', 'unchanged'):
                q['counts'].setdefault('regret_'+k, 0)
                q['counts']['regret_'+k] += int(r['regret_change'] == k)
            q['regret_before'] += F(r['regret_before']); q['regret_after'] += F(r['regret_after'])
            q['regret_max_after'] = max(q['regret_max_after'], F(r['regret_after']))
            for k in ('CE_before', 'CE_after', 'CE_delta'):
                q[k] += r[k]
            q['CE_decline_contribution'] += min(0., r['CE_delta'])
            q['CE_rise_contribution'] += max(0., r['CE_delta'])
            cross = r['CE_direction']+'|regret='+r['regret_change']+'|action='+str(r['changed'])
            q['cross'][cross] = q['cross'].get(cross, 0) + 1
    for key in ('critical:False', 'critical:True', 'region:free', 'region:high-confidence', 'region:critical',
                'multiplicity:single', 'multiplicity:multiple', 'teacher_multiple_optima:False',
                'teacher_multiple_optima:True', 'E2_core:False', 'E2_core:True'):
        groups.setdefault(key, None)
    result = {}
    for key, q in groups.items():
        if q is None:
            result[key] = dict(states=0, counts=None, cross=None, mean_regret_after=None, mean_CE_delta=None)
            continue
        n = q['states']
        for k in ('regret_before', 'regret_after', 'regret_max_after'):
            q[k] = str(q[k])
        q['mean_regret_after'] = str(F(q['regret_after']) / n)
        q['mean_CE_delta'] = q['CE_delta'] / n
        q['point_after_rate'] = q['counts']['point_after'] / n
        q['optimal_after_rate'] = q['counts']['optimal_after'] / n
        result[key] = q
    return result


def old_counts(rows, meta):
    result = {}
    for r, m in zip(rows, meta):
        for key in ('all', m['config'], r['multiplicity']):
            q = result.setdefault(key, {k:0 for k in ('states','changed','regret_increased','regret_decreased',
                'point_before','point_after','optimal_before','optimal_after','high_enter','high_exit','mask_errors')})
            q['states'] += 1
            for name in ('changed','point_before','point_after','optimal_before','optimal_after','high_enter','high_exit'):
                q[name] += int(r[name])
            q['regret_increased'] += int(r['regret_change'] == 'increase')
            q['regret_decreased'] += int(r['regret_change'] == 'decrease')
            q['mask_errors'] += int(r['mask_error'])
    return result
