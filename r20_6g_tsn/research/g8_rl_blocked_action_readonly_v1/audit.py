"""Match already recorded trajectories. Never simulate, rescore, fit, or alter actions."""
import gzip
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'r20_6g_tsn/artifacts/g8_rl_terminal_fair_v1'
OUT = ROOT / 'r20_6g_tsn/artifacts/g8_rl_blocked_action_readonly_v1'
KEYS = ('time_excess', 'average_excess', 'worst_flow_miss', 'on_time_ratio', 'satisfied_ratio')
SIGNS = (1, 1, 1, -1, -1)
TAU = F(1, 100000000)


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def load_trace(r):
    raw = (ROOT / r['path']).read_bytes()
    assert sha256(raw).hexdigest() == r['sha256']
    return json.loads(gzip.decompress(raw).decode('utf-8'))


def advance(h, row):
    h.update(json.dumps([row['tick'], row['action']], separators=(',', ':')).encode('utf-8') + b'\n')


def cost(r, ref):
    return tuple(100 * sign * (F(r['values'][k]) - F(ref['values'][k])) for k, sign in zip(KEYS, SIGNS))


def category(d):
    feasible = all(v <= TAU for v in d[1:])
    return ('time_gain' if d[0] < -TAU else 'time_loss' if d[0] > TAU else 'time_equal') + ('_side_feasible' if feasible else '_side_infeasible')


def main():
    assert not OUT.exists()
    records = read(SOURCE / 'records.json')
    refs = {(r['metadata']['split'], r['metadata']['index']): r for r in records
            if r['metadata']['kind'] in ('reference', 'rule_evaluation') and r['metadata']['rule'] == 'recent'}
    assert len(refs) == 64
    targets = []
    by_key = defaultdict(list)
    loaded = set()
    for record in records:
        meta = record['metadata']
        if not (meta['kind'] == 'evaluation' and meta['method'] == 'R' and meta['mode'] == 'greedy'):
            continue
        trace = load_trace(record); loaded.add(record['count'])
        assert all(row['action'] == row['baseline_action'] for row in trace['actions'])
        learning = {r['decision']: r for r in trace['learning']}
        h = sha256()
        for row in trace['actions']:
            j = row['decision']
            if j in learning:
                lr = learning[j]
                valid = [k for k, ok in enumerate(lr['mask']) if ok]
                baseline = [k for k, x in enumerate(lr['x']) if x[34] == 1]
                assert len(baseline) == 1
                base = baseline[0]
                assert row['actions'][base] == row['baseline_action']
                if len(valid) > 1:
                    alt = max((k for k in valid if k != base), key=lambda k: lr['behavior_probabilities'][k])
                    margin = math.log(lr['behavior_probabilities'][base] / lr['behavior_probabilities'][alt]) - .1
                    if margin < -1e-12:
                        key = (meta['split'], meta['index'], j, row['public_request_sha256'], h.hexdigest(), row['actions'][alt])
                        target = dict(id=len(targets), model=meta['id'], arm=meta['arm'], seed=meta['seed'],
                            split=meta['split'], index=meta['index'], decision=j, tick=row['tick'],
                            recent=row['baseline_action'], alternative=row['actions'][alt], raw_recent_margin=margin,
                            public_request_sha256=row['public_request_sha256'], full_action_prefix_sha256=h.hexdigest(),
                            source_execution=record['count'], recorded_critic=lr['critic_before_batch_update'],
                            observed_alternative_execution_ids=[], single_switch_execution_ids=[])
                        targets.append(target); by_key[key].append(target['id'])
            advance(h, row)
    assert len(targets) == 131
    cases = {(t['split'], t['index']) for t in targets}
    observed = []; by_execution = {}; traces_scanned = 0
    for record in records:
        meta = record['metadata']
        if (meta.get('split'), meta.get('index')) not in cases:
            continue
        if meta['kind'] in ('reference', 'rule_evaluation') and meta.get('rule') == 'recent':
            continue  # The recorded recent path cannot execute a different action.
        trace = load_trace(record); loaded.add(record['count']); traces_scanned += 1
        h = sha256()
        for row in trace['actions']:
            key = (meta['split'], meta['index'], row['decision'], row['public_request_sha256'], h.hexdigest(), row['action'])
            ids = by_key.get(key)
            if ids:
                later = [a['decision'] for a in trace['actions'][row['decision'] + 1:] if a['action'] != a['baseline_action']]
                d = cost(record, refs[meta['split'], meta['index']])
                witness = dict(execution=record['count'], label=record['label'], split=meta['split'], index=meta['index'],
                    decision=row['decision'], action=row['action'], target_ids=ids,
                    later_nonrecent_decisions=later, single_switch_then_actual_recent=not later,
                    complete_path_cost_delta_pp=list(map(str, d)), category=category(d),
                    public_ingress_passed=record['public_ingress']['passed'],
                    metadata=meta)
                observed.append(witness); by_execution[record['count']] = witness
                for tid in ids:
                    targets[tid]['observed_alternative_execution_ids'].append(record['count'])
                    if not later:
                        targets[tid]['single_switch_execution_ids'].append(record['count'])
            advance(h, row)
    rows = []
    for arm in ('noVQ', 'VQ'):
        for seed in (42, 43, 44):
            for split in ('train', 'confirmation'):
                ts = [t for t in targets if t['arm'] == arm and t['seed'] == seed and t['split'] == split]
                executed = sorted({eid for t in ts for eid in t['observed_alternative_execution_ids']})
                singles = sorted({eid for t in ts for eid in t['single_switch_execution_ids']})
                rows.append(dict(arm=arm, seed=seed, split=split, blocked_rows=len(ts),
                    blocked_rows_with_actual_alternative=sum(bool(t['observed_alternative_execution_ids']) for t in ts),
                    blocked_rows_with_single_switch=sum(bool(t['single_switch_execution_ids']) for t in ts),
                    matched_execution_count=len(executed), single_switch_execution_count=len(singles),
                    all_matching_path_categories=dict(Counter(by_execution[eid]['category'] for eid in executed)),
                    single_switch_categories=dict(Counter(by_execution[eid]['category'] for eid in singles)),
                    target_indices=sorted({t['index'] for t in ts}),
                    matched_execution_ids=executed, single_switch_execution_ids=singles))
    overall = dict(blocked_model_state_records=len(targets), unique_case_state_action_keys=len(by_key),
        exact_prefix_alternative_covered_keys=sum(any(targets[tid]['observed_alternative_execution_ids'] for tid in tids) for tids in by_key.values()),
        exact_prefix_single_switch_covered_keys=sum(any(targets[tid]['single_switch_execution_ids'] for tid in tids) for tids in by_key.values()),
        matching_unique_executions=len(by_execution),
        matching_complete_path_categories=dict(Counter(w['category'] for w in by_execution.values())),
        single_switch_unique_executions=sum(w['single_switch_then_actual_recent'] for w in by_execution.values()),
        single_switch_categories=dict(Counter(w['category'] for w in by_execution.values() if w['single_switch_then_actual_recent'])),
        matching_gain_and_side_feasible_execution_ids=[eid for eid,w in by_execution.items() if w['category'] == 'time_gain_side_feasible'])
    OUT.mkdir(parents=True)
    result = dict(read_only=True, new_environment_executions=0, new_optimizer_steps=0, new_paths=0,
        source_manifest_sha256=sha256((SOURCE / 'delivery_manifest.json').read_bytes()).hexdigest(),
        consulted_trace_hashes_verified=len(loaded), candidate_traces_scanned=traces_scanned,
        matching_rule='same frozen split/index, identical full executed tick/action prefix, identical public-request hash, and actual selected alternative',
        single_switch_rule='in addition, every subsequent recorded action equals actual recent on that subsequent realized state',
        no_counterfactual_paths_constructed=True, no_network_rescoring=True,
        tolerance_pp=str(TAU), overall=overall, per_model=rows, targets=targets, observed=observed)
    with (OUT / 'analysis.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(overall))
    for r in rows:
        print(json.dumps({k:v for k,v in r.items() if not k.endswith('_ids')}))


if __name__ == '__main__':
    main()
