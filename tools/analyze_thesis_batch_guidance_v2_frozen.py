"""Read frozen v2 logs/tensors only: no simulator, policy construction or forward.

Derived distributions are arithmetic readouts on recorded score vectors. They
are not rollouts or estimates of counterfactual business performance.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'r20_6g_tsn/artifacts/thesis_batch_guidance_v2_pilot'
ARMS = ('history', 'VQ_plain', 'VQ_guided')
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stats(values):
    x = np.asarray(values, dtype=float)
    return {'n': len(x), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'min': float(x.min()), 'max': float(x.max())} if len(x) else None


def prob(score):
    z = np.asarray(score, dtype=float) / .25
    w = np.exp(z-z.max())
    return w/w.sum()


def pick(p, q):
    return min(int(np.searchsorted(np.cumsum(p), q, side='right')), len(p)-1)


def main():
    protected = [BASE / n for n in ('stop_record.json', 'budget.json', 'result.json')]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    result = {'scope': 'existing logs and tensors only; zero forwards, rollouts or updates',
              'updates': {}, 'weights': {}, 'decision_readouts': {}, 'initial_final': {}}
    reference = read(BASE/'reference.json')['training_floor']
    index = read(BASE/'record_index.json')
    for seed in SEEDS:
        for arm in ARMS:
            key = f'{seed}/{arm}'
            logs = [read(BASE/f'updates/{seed}/{arm}/e{e:02}.json') for e in range(1, 17)]
            epochs = [r for log in logs for r in log['epochs']]
            result['updates'][key] = {
                'epoch4_pre_step_KL': stats([l['epochs'][-1]['full_categorical_KL'] for l in logs]),
                'last8_epoch4_pre_step_KL': stats([l['epochs'][-1]['full_categorical_KL'] for l in logs[8:]]),
                'PPO_ratio_clip_active_epochs': sum(r['clip_fraction'] > 0 for r in epochs),
                'global_gradient_clip_active_epochs': sum(r['gradient_norm_before_clip'] > .5 for r in epochs),
                'actor_head_gradient': stats([r['actor_head_gradient'] for r in epochs]),
                'critic_head_gradient': stats([r['critic_head_gradient'] for r in epochs]),
                'actor_loss_epoch4_minus_epoch1': stats([l['epochs'][-1]['actor']-l['epochs'][0]['actor'] for l in logs]),
                'first8_raw_training_return': stats([l['raw_terminal'] for l in logs[:8]]),
                'last8_raw_training_return': stats([l['raw_terminal'] for l in logs[8:]]),
                'final_multipliers': logs[-1]['multipliers_after'],
                'last8_mean_sample_constraint_deficit': {
                    f: float(np.mean([reference[f]-l['flow'][f] for l in logs[8:] if l['flow'][f] is not None]))
                    for f in reference},
            }
            w0 = torch.load(BASE/f'checkpoints/{seed}/{arm}/e00.pt', map_location='cpu', weights_only=True)['model']
            w1 = torch.load(BASE/f'checkpoints/{seed}/{arm}/e16.pt', map_location='cpu', weights_only=True)['model']
            weights = {}
            for prefix in ('encoder.', 'actor.', 'value.'):
                a = torch.cat([v.flatten() for k, v in w0.items() if k.startswith(prefix)])
                b = torch.cat([v.flatten() for k, v in w1.items() if k.startswith(prefix)])
                weights[prefix] = {'delta_L2': float(torch.linalg.vector_norm(b-a)),
                                   'relative_delta_L2': float(torch.linalg.vector_norm(b-a)/torch.linalg.vector_norm(a))}
            weights['actor_pairwise_global_bound_e00'] = float(2*w0['actor.2.weight'].abs().sum())
            weights['actor_pairwise_global_bound_e16'] = float(2*w1['actor.2.weight'].abs().sum())
            result['weights'][key] = weights
            files = sorted((BASE/f'records/development/{seed}/{arm}/e16').glob('*/*.json'))
            tv, span, prior_span, kl, overcap, prior_overcap, root = [], [], [], [], [], [], []
            changes = tops = count_changes = decisions = matched = changed_runs = changed_actions = 0
            matched_delta, matched_tv = [], []
            terminal = Counter()
            never, totalmiss, sec = [], [], []
            for file in files:
                record = read(file)
                terminal.update(record['summary']['miss_by_failure_reason'])
                never.append(record['summary']['miss_never_attempted'])
                totalmiss.append(record['summary']['generated']-record['summary']['on_time'])
                sec.append(record['summary']['decision_seconds_mean'])
                initial = read(BASE/f'records/development/{seed}/initial_guided/e00/{file.parent.name}/{file.name}') if arm == 'VQ_guided' else None
                if initial:
                    a0 = [d['chosen'] for d in initial['decisions']]
                    a1 = [d['chosen'] for d in record['decisions']]
                    changed_runs += a0 != a1
                    changed_actions += sum(a != b for a, b in zip(a0, a1))
                    old = {(d['tick'], d['public_observation_sha256']): d for d in initial['decisions']}
                for i, d in enumerate(record['decisions']):
                    if len(d['actions']) <= 1:
                        continue
                    decisions += 1
                    f = np.asarray(d['network_residual'])
                    m = np.asarray(d['VQ_marginal']) if arm == 'VQ_guided' else np.zeros(len(f))
                    p, b = prob(f+m), prob(m)
                    counts = np.asarray([sum(pid is not None for pid in a) for a in d['actions']])
                    assert pick(p, d['quantile']) == d['choice']
                    bc = pick(b, d['quantile'])
                    changes += bc != d['choice']
                    count_changes += counts[bc] != counts[d['choice']]
                    tops += m[int(np.argmax(f+m))] < m.max()-1e-12
                    tv.append(float(np.abs(p-b).sum()/2))
                    span.append(float(np.ptp(f)))
                    prior_span.append(float(np.ptp(m)))
                    kl.append(float(np.sum(p*np.log(p/b))))
                    overcap.append(float(p[counts > 2].sum()))
                    prior_overcap.append(float(b[counts > 2].sum()))
                    if i == 0:
                        root.append({'network_span': float(np.ptp(f)), 'prior_span': float(np.ptp(m)),
                                     'prob_batch_over2': float(p[counts > 2].sum()),
                                     'prior_prob_batch_over2': float(b[counts > 2].sum()),
                                     'prior_best_minus_best_2packet_residual': float(m.max()-max(m[counts == 2])),
                                     'network_4packet_minus_mean_2packet': float(f[counts == 4][0]-f[counts == 2].mean())})
                    if initial:
                        previous = old.get((d['tick'], d['public_observation_sha256']))
                        if previous and previous['actions'] == d['actions']:
                            matched += 1
                            oldf = np.asarray(previous['network_residual'])
                            matched_delta.append(float(np.ptp(f-oldf)))
                            oldp = prob(oldf+np.asarray(previous['VQ_marginal']))
                            matched_tv.append(float(np.abs(p-oldp).sum()/2))
            result['decision_readouts'][key] = {
                'existing_records': len(files), 'nontrivial_decisions': decisions,
                'network_score_span': stats(span), 'prior_score_span': stats(prior_span),
                'same_history_total_vs_prior_TV': stats(tv), 'same_history_total_vs_prior_KL': stats(kl),
                'same_quantile_action_changes_vs_prior': changes,
                'same_quantile_count_changes_vs_prior': count_changes,
                'network_argmax_below_max_prior': tops,
                'mean_probability_batch_over2': float(np.mean(overcap)),
                'mean_prior_probability_batch_over2': float(np.mean(prior_overcap)),
                'initial_decision': root[0],
                'miss_by_recorded_reason_total': dict(terminal),
                'mean_missed': float(np.mean(totalmiss)), 'mean_never_attempted': float(np.mean(never)),
                'mean_decision_seconds': float(np.mean(sec)),
            }
            if arm == 'VQ_guided':
                result['initial_final'][key] = {
                    'changed_whole_trajectories_of12': changed_runs,
                    'different_choices_at_equal_tick_including_endogenous_states': changed_actions,
                    'matched_exact_public_states': matched,
                    'matched_state_action_contrast_delta_span': stats(matched_delta),
                    'matched_state_total_policy_TV': stats(matched_tv)}
    result['rule_record_summaries'] = {}
    for arm in ('paced_EDF', 'forecast_two_window', 'myopic_VQ', 'anchor_only'):
        rows = [v for k, v in index.items() if k.startswith(f'development/rule/{arm}/')]
        reasons = Counter()
        for r in rows:
            reasons.update(r['miss_by_failure_reason'])
        result['rule_record_summaries'][arm] = {
            'records': len(rows), 'mean_P_s': float(np.mean([r['P_s'] for r in rows])),
            'mean_decision_seconds': float(np.mean([r['decision_seconds_mean'] for r in rows])),
            'mean_missed': float(np.mean([r['generated']-r['on_time'] for r in rows])),
            'mean_never_attempted': float(np.mean([r['miss_never_attempted'] for r in rows])),
            'mean_miss_by_recorded_reason': {k: v/len(rows) for k, v in reasons.items()}}
    assert hashes == {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    result['unchanged_sealed_hashes'] = hashes
    output = BASE/'review/frozen_attribution.json'
    serialized = json.dumps(result, ensure_ascii=False, indent=2,
                            default=lambda value: value.item())
    output.write_text(serialized+'\n', encoding='utf-8')
    print(output.relative_to(ROOT))


if __name__ == '__main__':
    main()
