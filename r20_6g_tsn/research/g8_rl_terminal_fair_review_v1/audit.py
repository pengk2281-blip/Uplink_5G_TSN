"""Read frozen artifacts only. No simulator, optimizer, policy scoring or new paths."""
import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'r20_6g_tsn/artifacts/g8_rl_terminal_fair_v1'
OUT = ROOT / 'r20_6g_tsn/artifacts/g8_rl_terminal_fair_review_v1'
KEYS = ('time_excess', 'average_excess', 'worst_flow_miss', 'on_time_ratio', 'satisfied_ratio')
SIGNS = (1, 1, 1, -1, -1)
TAU = F(1, 100000000)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def vector(row, reference):
    return tuple(100 * s * (F(row[k]) - F(reference[k])) for k, s in zip(KEYS, SIGNS))


def mean(rows):
    return tuple(sum(r[j] for r in rows) / len(rows) for j in range(5))


def numbers(row):
    return [float(v) for v in row]


def main():
    start = monotonic()
    assert not OUT.exists(), 'Review output already exists; no overwrite.'
    receipt = read(SOURCE / 'final_receipt.json')
    manifest = read(SOURCE / 'delivery_manifest.json')
    assert digest(SOURCE / 'delivery_manifest.json') == receipt['manifest_sha256']
    mismatches = [name for name, expected in manifest['bindings'].items()
                  if not (ROOT / name).is_file() or digest(ROOT / name) != expected]
    assert not mismatches, mismatches
    print('Frozen bindings independently verified:', len(manifest['bindings']), flush=True)
    decision = read(SOURCE / 'decision.json')
    records = read(SOURCE / 'records.json')
    counters = [read(p) for p in sorted((SOURCE / 'counter').glob('*.json'))]
    completed = [read(p) for p in sorted((SOURCE / 'completed').glob('*.json'))]
    assert len(records) == len(counters) == len(completed) == 2700
    assert records == completed
    assert [r['count'] for r in records] == list(range(1, 2701))
    for count, record in zip(counters, records):
        assert (count['count'], count['label'], count['metadata']) == (record['count'], record['label'], record['metadata'])
        assert record['public_ingress']['passed']
        assert record['public_ingress']['registrations'] == 78
        assert record['public_ingress']['reports'] == 2048
        assert record['public_ingress']['watermark'] == 1966080
        assert record['public_ingress']['final_release_tick'] == 1969920
        assert not record['public_ingress']['private_metrics_used_for_training_reward']
        assert record['checks']['decisions'] == 128
    counts = Counter(r['metadata']['kind'] for r in records)
    assert counts == dict(gate=4, reference=32, demo=32, training=768, rule_evaluation=64, evaluation=1800)
    assert len(list((SOURCE / 'runs').glob('*.json.gz'))) == 2700
    assert not list((SOURCE / 'partial').glob('*'))
    assert not (SOURCE / 'failure.json').exists()
    assert not (SOURCE / 'watchdog_stop.json').exists()
    assert decision['completed'] and decision['stopped_at'] == 'completed'
    assert decision['run_seconds'] < 7200 and max(c['elapsed_seconds'] for c in counters) < 7140
    assert read(SOURCE / 'public_ingress_gate.json')['passed']
    assert read(SOURCE / 'technical16_gate.json')['passed']
    seal = read(SOURCE / 'weights_seal.json')
    generation = read(SOURCE / 'confirmation_generation.json')
    assert generation['after_weights_seal_sha256'] == digest(SOURCE / 'weights_seal.json')
    assert seal['new_starts'] == generation['new_starts'] == 836
    assert not seal['confirmation_generated'] and seal['all_final_weights']
    assert len(seal['models']) == 15
    sealed = {m['id']: m for m in seal['models']}
    for r in records:
        if r['metadata']['kind'] == 'evaluation':
            assert r['actor_hash'] == sealed[r['metadata']['id']]['actor_hash']
    refs = {(r['metadata']['split'], r['metadata']['index']): r['values'] for r in records
            if r['metadata']['kind'] in ('reference', 'rule_evaluation') and r['metadata']['rule'] == 'recent'}
    evaluations = [r for r in records if r['metadata']['kind'] == 'evaluation']
    case = {(r['metadata']['id'], r['metadata']['split'], r['metadata']['index'], r['metadata']['mode']):
            vector(r['values'], refs[r['metadata']['split'], r['metadata']['index']]) for r in evaluations}
    models = read(SOURCE / 'model_results.json')
    summaries = []
    for m in models:
        result = dict(id=m['id'], seed=m['seed'], method=m['method'], arm=m['arm'],
                      qualification=m['deployment_qualification'], splits={},
                      accepted_updates=m['accepted_updates'], time_signal_episodes=m['time_signal_episodes'])
        for split, n in (('train', 8), ('confirmation', 32)):
            result['splits'][split] = {}
            for mode in ('greedy', 'sample1', 'sample2', 'sampled'):
                rows = [case[m['id'], split, i, mode] if mode != 'sampled' else
                        tuple((a + b) / 2 for a, b in zip(case[m['id'], split, i, 'sample1'],
                                                        case[m['id'], split, i, 'sample2'])) for i in range(n)]
                expected = m['splits'][split][mode]
                avg = mean(rows)
                assert avg == tuple(map(F, expected['mean_cost_delta_pp']))
                deletions = [mean(rows[:i] + rows[i + 1:]) for i in range(n)]
                assert deletions == [tuple(map(F, d)) for d in expected['deletion_cost_vectors']]
                assert all(v <= TAU for v in avg[1:]) == expected['side_feasible']
                assert sum(r[0] < -TAU for r in rows) == expected['positive_time_samples']
                result['splits'][split][mode] = dict(
                    mean_cost_delta_pp=numbers(avg), exact_mean_cost_delta_pp=list(map(str, avg)),
                    side_feasible=expected['side_feasible'],
                    max_positive_side_residual_pp=float(F(expected['max_positive_side_residual_pp'])),
                    positive_time_indices=[i for i, r in enumerate(rows) if r[0] < -TAU],
                    negative_time_indices=[i for i, r in enumerate(rows) if r[0] > TAU],
                    best_index=expected['best_index'], best_share=expected['best_share_of_net_benefit'],
                    delete_best_cost_vector_pp=numbers(deletions[expected['best_index']]),
                    all_leave_one_side_feasible=all(all(v <= TAU for v in row[1:]) for row in deletions),
                    case_cost_vectors_exact=[list(map(str, r)) for r in rows],
                    absolute_metrics_percent=numbers(map(F, expected['absolute_metrics_percent'])))
        gaps = {mode: [b - a for a, b in zip(
            result['splits']['train'][mode]['mean_cost_delta_pp'],
            result['splits']['confirmation'][mode]['mean_cost_delta_pp'])] for mode in ('greedy', 'sampled')}
        for mode in gaps:
            assert all(abs(a - float(F(b))) < 1e-12 for a, b in zip(gaps[mode], m['generalization_relative_cost_gap_pp'][mode]))
        result['relative_generalization_gap_pp'] = gaps
        result['absolute_generalization_gap_pp'] = {mode: [b - a for a, b in zip(
            result['splits']['train'][mode]['absolute_metrics_percent'],
            result['splits']['confirmation'][mode]['absolute_metrics_percent'])] for mode in ('greedy', 'sampled')}
        summaries.append(result)
    print('All means, side feasibility, leave-one-out vectors and generalization gaps verified.', flush=True)
    # Read actual frozen executions; never re-score a policy or generate new trajectories.
    signatures = {}
    action_counts = defaultdict(Counter)
    input_counts = defaultdict(Counter)
    for r in evaluations:
        meta = r['metadata']; sid = meta['id']; key = (sid, meta['split'], meta['mode'])
        with gzip.open(ROOT / r['path'], 'rt', encoding='utf-8') as stream:
            trace = json.load(stream)
        assert trace['actor_hash'] == r['actor_hash']
        assert trace['full_FLUSH'] and not trace['controller_has_future_capability']
        assert not trace['offline_future_metadata']
        assert len(trace['actions']) == 128 and len(trace['learning']) == 12
        action_counts[key]['episodes'] += 1
        for row in trace['actions']:
            action_counts[key]['decisions'] += 1
            action_counts[key]['different_from_actual_recent'] += row['action'] != row['baseline_action']
        for row in trace['learning']:
            action_counts[key]['learning_rows'] += 1
            action_counts[key]['multi_H_rows'] += sum(row['mask']) > 1
            action_counts[key]['actual_vs_greedy_mismatches'] += row['chosen'] != row['greedy_index']
            vq_values = [x[j] for x in row['x'] for j in (*range(25, 33), 48, 49)]
            input_counts[sid]['VQ_nonzero_rows'] += any(v != 0 for v in vq_values)
            input_counts[sid]['rows'] += 1
            if meta['arm'] == 'noVQ':
                assert not any(vq_values)
        signature = tuple((a['tick'], a['action']) for a in trace['actions'])
        signatures[sid, meta['split'], meta['index'], meta['mode']] = signature
    equality = {}
    for seed in (42, 43, 44):
        same = 0
        different_cases = []
        for split, n in (('train', 8), ('confirmation', 32)):
            for i in range(n):
                for mode in ('greedy', 'sample1', 'sample2'):
                    values = [signatures[f'{method}_{arm}_seed{seed}', split, i, mode]
                              for method in ('O', 'R') for arm in ('noVQ', 'VQ')]
                    equal = all(v == values[0] for v in values)
                    same += equal
                    if not equal:
                        different_cases.append(dict(split=split, index=i, mode=mode,
                            differing_decisions_relative_to_O_noVQ=[sum(a != b for a, b in zip(values[0], value)) for value in values]))
        equality[str(seed)] = dict(equal_four_arm_action_trajectories=same, compared=120,
            different_cases=different_cases)
    optimizer = Counter(); backtracking = 0; updates = {}
    for m in models:
        if m['method'] == 'BC':
            quality = read(SOURCE / 'BC' / f"seed{m['seed']}.json")
            assert quality['updates'] == 256 and quality['unique_labels'] == 384
            optimizer['BC_actor'] += quality['updates']
            continue
        logs = [read(p) for p in sorted((SOURCE / 'updates' / m['id']).glob('*.json'))]
        commitments = [read(p) for p in sorted((SOURCE / 'commitments' / m['id']).glob('*.json'))]
        assert len(logs) == len(commitments) == 8
        train = [r for r in records if r['metadata']['kind'] == 'training' and r['metadata']['id'] == m['id']]
        assert [r['metadata']['episode'] for r in train] == list(range(1, 65))
        for j, (log, commitment) in enumerate(zip(logs, commitments)):
            batch = train[j * 8:j * 8 + 8]
            assert log['commitment'] == commitment
            assert commitment['before_next_execution'] == batch[0]['count']
            assert commitment['actor_hash'] == log['actor_before']
            assert log['public_terminal_receipts'] == [r['public_ingress']['public_dto_sha256'] for r in batch]
            assert all(r['actor_hash'] == log['actor_before'] for r in batch)
            if j > 0:
                assert logs[j - 1]['actor_after'] == log['actor_before']
                assert commitment['prior_report_hashes'] == logs[j - 1]['public_terminal_receipts']
            if m['method'] == 'R':
                assert log['coefficients'] == commitment['coefficients']
            if not log['accepted']:
                assert log['actor_before'] == log['actor_after']
            backtracking += len(log['candidates'])
        assert logs[-1]['actor_after'] == sealed[m['id']]['actor_hash']
        optimizer.update(RL_actor=8, RL_critic=8)
        updates[m['id']] = dict(accepted=sum(x['accepted'] for x in logs),
            restoration=sum(x['restoration'] for x in logs),
            direct_time_nonzero_episodes=sum(x['direct_time_nonzero_episodes'] for x in logs),
            actor_final_differs_from_initial=logs[0]['actor_before'] != logs[-1]['actor_after'],
            gradient_norm_min=min(x['actor_gradient_norm'] for x in logs),
            gradient_norm_max=max(x['actor_gradient_norm'] for x in logs))
    assert dict(optimizer) == decision['optimizer_counts']
    assert backtracking <= 384
    result = dict(date='2026-10-16', read_only_artifact_review=True, new_environment_executions=0,
        new_optimizer_steps=0, new_paths=0, source_receipt_sha256=digest(SOURCE / 'final_receipt.json'),
        independent_hash_bindings_verified=len(manifest['bindings']), frozen_inputs_unchanged=True,
        protocol_checks_passed=True, no_failure_or_watchdog_record=True,
        execution_counts=dict(counts), completed=2700, historical_starts=3278,
        experiment_seconds=decision['run_seconds'], execution_cap=2700, runtime_cap=7200,
        last_execution_started_seconds=max(c['elapsed_seconds'] for c in counters),
        optimizer_counts=dict(optimizer), backtracking_checks=backtracking,
        four_arm_action_equality=equality,
        action_counts=[dict(id=k[0], split=k[1], mode=k[2], **v) for k, v in action_counts.items()],
        VQ_input_counts=dict(input_counts), updates=updates, models=summaries,
        scientific_decision=read(SOURCE / 'scientific_decision.json'),
        review_seconds=monotonic() - start)
    OUT.mkdir(parents=True)
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('models', 'action_counts', 'VQ_input_counts', 'updates')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
