"""Independent causal arithmetic audit; certify evidence, never open G8."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import json
import math
import os
import re
import subprocess
import sys

from ..experiments.stage8_shadow_gateway_probe import (
    OUT, CONFIG, PLAN, CHECKPOINTS, capture, read, replay, summary, counterfactuals, old_mechanism_audit)
from ..experiments.stage7_suite import load_suite
from ..experiments.run_stage7 import portable, semantic_value, digest
from ..experiments.run_stage8 import mechanism_audit
from .stage7_integrity import ROOT, WORKSPACE, sha, write
from rl_training.ppo_runtime import PPO
from rl_training.train_ppo import bindings


def project(jobs, c):
    """Independent strict-boundary/buffer arithmetic (no shadow/simulator helper)."""
    batches, drops, late = defaultdict(list), set(), set()
    for pid, entry, deadline, bits in sorted(jobs, key=lambda x: (x[1], x[0])):
        b = c.cqf_phase_ticks+((entry-c.cqf_phase_ticks)//c.cqf_cycle_ticks+1)*c.cqf_cycle_ticks
        batches[b].append((pid, deadline, bits))
    for b, batch in batches.items():
        admitted = 0
        for pid, deadline, bits in batch:
            if bits <= 0 or bits > c.cqf_cycle_bits or admitted >= c.cqf_buffer_packets:
                drops.add(pid)
            else:
                admitted += 1
                if b+c.cqf_cycle_ticks > deadline:
                    late.add(pid)
    return dict(loss=len(drops|late), drop=len(drops), late=len(late),
                excess=sum(max(0, len(v)-c.cqf_gate_packets) for v in batches.values()),
                bits=sum(max(0, sum(t[2] for t in v)-c.cqf_cycle_bits) for v in batches.values()))


def paths(c, tick, ready, deadline, bits, attempts):
    slots = []
    if attempts:
        for cycle in range(tick//c.calendar_period_ticks, deadline//c.calendar_period_ticks+1):
            for w in c.windows:
                a = cycle*c.calendar_period_ticks+w.start_tick
                end = cycle*c.calendar_period_ticks+w.end_tick
                entry = end+c.decode_ticks+c.forwarding_ticks
                delivery = c.cqf_phase_ticks+((entry-c.cqf_phase_ticks)//c.cqf_cycle_ticks+2)*c.cqf_cycle_ticks
                if max(tick, ready) <= a <= deadline and bits <= w.budget_bits and delivery <= deadline:
                    slots.append((a, end))
    pairs = [(a, nxt) for a, e in slots for nxt, _ in slots
             if attempts >= 2 and nxt >= e+c.decode_ticks+c.feedback_ticks+c.preparation_ticks]
    return (2 if pairs else int(bool(slots))), [a for a, _ in slots], pairs


def independent_rows(report, c, scenario):
    checked = 0
    for i, d in enumerate(report['shadow_decisions']):
        ctx, snap = d['context'], d['snapshot']; tick = ctx['tick']
        if snap['tick'] != tick or ctx != report['decisions'][i]['context'] or d['executed_original_action'] != report['rl_steps'][i]['action']:
            raise ValueError('snapshot/context/action not the physical decision prefix')
        known = {p['packet_id']: p for p in snap['packets']}
        expected = {p.packet_id: {'packet_id': p.packet_id, 'flow_id': p.flow_id,
                    'generation_tick': p.generation_tick, 'deadline_tick': p.generation_tick+p.deadline_duration_ticks,
                    'payload_bytes': p.payload_bytes} for p in scenario.packets
                    if p.generation_tick <= tick and p.packet_id not in dict(scenario.gateway_entries)}
        if known != expected or snap['feedback'] != ctx['feedback_history']:
            raise ValueError('future/hidden packet or unmatched returned feedback')
        fb = {(r['packet_id'], r['attempt']): r for r in snap['feedback']}
        if any(r['tick'] > tick for r in fb.values()):
            raise ValueError('future feedback')
        confirmed, confirmed_ids = [], set()
        for r in sorted(fb.values(), key=lambda x: (x['tick'], x['packet_id'], x['attempt'])):
            pid = r['packet_id']
            if r['success'] and pid not in confirmed_ids:
                p = known[pid]
                confirmed.append((pid, r['tick']-c.feedback_ticks+c.forwarding_ticks,
                                  p['deadline_tick'], (p['payload_bytes']+c.wire_overhead_bytes)*8))
                confirmed_ids.add(pid)
        counts, latest = Counter(), {}
        for pid, tx, op in ctx['service_history']:
            if tx > tick or pid not in known:
                raise ValueError('future service history')
            n, w_id = op.split(':'); w = next(w for w in c.windows if w.opportunity_id == w_id)
            if tx != int(n)*c.calendar_period_ticks+w.start_tick:
                raise ValueError('non-calendar service history')
            counts[pid] += 1; latest[pid] = int(n)*c.calendar_period_ticks+w.end_tick
        pending = [(pid, e+c.decode_ticks+c.forwarding_ticks, known[pid]['deadline_tick'],
                    (known[pid]['payload_bytes']+c.wire_overhead_bytes)*8) for pid, e in latest.items()
                   if pid not in confirmed_ids and (pid, counts[pid]) not in fb]
        active, unknown = {}, []
        for pid, p in known.items():
            if pid in confirmed_ids:
                continue
            n = counts[pid]; f = fb.get((pid, n)) if n else None
            if n and f is None:
                unknown.append(pid); continue
            if f and (f['success'] or n >= c.max_attempts):
                continue
            ready = p['generation_tick']+c.preparation_ticks if n == 0 else f['tick']+c.preparation_ticks
            bits = (p['payload_bytes']+c.radio_overhead_bytes)*8
            active[pid] = (paths(c, tick, ready, p['deadline_tick'], bits, c.max_attempts-n)[0],
                           paths(c, tick+1, ready, p['deadline_tick'], bits, c.max_attempts-n)[0])
        before, pending_before = project(confirmed, c), project(confirmed+pending, c)
        # History coefficients reconstructed from already reported settlements only.
        z, ewma, total, miss = defaultdict(Fraction), defaultdict(Fraction), Counter(), Counter()
        for settlement in report['proxy_settlements']:
            if settlement['reported_at_tick'] <= tick:
                if settlement['deadline_tick'] > tick:
                    raise ValueError('history before settlement')
                f, n, m = settlement['flow_id'], settlement['N'], settlement['M']
                z[f] = max(Fraction(0), z[f]+m-Fraction(n, 10))
                ewma[f] += (1-Fraction(3, 4)**n)*(Fraction(m, n)-ewma[f])
                total[f] += n; miss[f] += m
        for row in d['rows']:
            action = row['action']; p = ctx['candidates'][action-1] if action else None
            selected = p['packet_id'] if p else None
            extra = [] if p is None else [(selected, ctx['end_tick']+c.decode_ticks+c.forwarding_ticks,
                    p['deadline_tick'], (known[selected]['payload_bytes']+c.wire_overhead_bytes)*8)]
            after = project(confirmed+pending+extra, c)
            lost = sorted(pid for pid, (h, skip) in active.items() if h > 0 and skip == 0 and pid != selected)
            reserve = sorted(pid for pid, (h, skip) in active.items() if h == 2 and skip < 2 and pid != selected)
            fail = 0
            if p:
                h, slots, pairs = paths(c, tick, p['ready_tick'], p['deadline_tick'], p['pdu_bits'], c.max_attempts-p['attempt_count'])
                skip = paths(c, tick+1, p['ready_tick'], p['deadline_tick'], p['pdu_bits'], c.max_attempts-p['attempt_count'])[0]
                if (row['H']['H_now'], row['H']['H_skip'], row['H']['nominal_slots'], row['H']['legal_one_failure_pairs']) != (h, skip, slots, portable(pairs)):
                    raise ValueError('retry reachability differs independently')
                fail = int(p['attempt_count']+1 >= c.max_attempts or not any(a == tick for a, _ in pairs))
                tier = 0 if h > 0 and skip == 0 else 1 if h == 2 and skip < 2 else 2
                f = p['flow_id']
                if (Fraction(row['Z']), Fraction(row['EWMA']), Fraction(row['cumulative'])) != (z[f], ewma[f], Fraction(miss[f], total[f]) if total[f] else 0):
                    raise ValueError('different history label/clock/statistic')
            else:
                tier = 3 if ctx['candidates'] else 0
            expected_row = {'selected_id': selected, 'tier': tier, 'S1_loss_delta_lower': 0,
                'S1_loss_delta_upper': after['loss']-before['loss'],
                'S1_current_action_marginal_upper': after['loss']-pending_before['loss'],
                'S1_drop_lower': before['drop'], 'S1_drop_upper': after['drop'],
                'S1_late_lower': before['late'], 'S1_late_upper': after['late'],
                'S2_new_path_loss_lower': len(lost), 'S2_new_path_loss_upper': len(lost)+fail,
                'S2_new_path_loss_ids': lost, 'retry_reserve_loss': len(reserve), 'retry_reserve_loss_ids': reserve,
                'already_timing_infeasible': sum(h == 0 for h, _ in active.values()),
                'unreported_attempt_ids': sorted(unknown), 'S3_gate_excess_lower': before['excess'],
                'S3_gate_excess_upper': after['excess'], 'S3_gate_excess_bits_upper': after['bits']}
            mismatches = {k: (row[k], v) for k, v in expected_row.items()
                          if (sorted(row[k]) if k.endswith('_ids') else row[k]) != v}
            if mismatches:
                raise ValueError('independent CQF/path risk differs: '+str(mismatches))
            checked += 1
    return checked


def reward_audit(report):
    n = len(report['rl_steps'])
    if n != len(report['shadow_decisions']) or n != len(report['shadow_reward_replays']):
        raise ValueError('reward replay dropped an idle/end step')
    if sum(r['base_reward'] for r in report['shadow_reward_replays'])+report['initial_reward'] != report['metrics']['on_time']:
        raise ValueError('base reward/denominator differs')
    for step, d, r in zip(report['rl_steps'], report['shadow_decisions'], report['shadow_reward_replays']):
        base = r['base_reward']; shadow = r['new_confirmed_shadow_losses']
        z, ewma, cumulative = (float(Fraction(r['penalties'][k])) for k in ('Z', 'EWMA', 'cumulative'))
        expected_penalties = dict(Z=Fraction(0), EWMA=Fraction(0), cumulative=Fraction(0))
        zs, es, ns, ms = defaultdict(Fraction), defaultdict(Fraction), Counter(), Counter()
        for sr in report['proxy_settlements']:
            f, nn, mm = sr['flow_id'], sr['N'], sr['M']
            delta = mm-Fraction(nn, 10)
            if r['decision_tick'] < sr['reported_at_tick'] <= r['reported_at_tick']:
                expected_penalties['Z'] += zs[f]*delta
                expected_penalties['EWMA'] += es[f]*delta
                expected_penalties['cumulative'] += (Fraction(ms[f], ns[f]) if ns[f] else 0)*delta
            zs[f] = max(Fraction(0), zs[f]+delta)
            es[f] += (1-Fraction(3, 4)**nn)*(Fraction(mm, nn)-es[f])
            ns[f] += nn; ms[f] += mm
        if any(Fraction(r['penalties'][k]) != v for k, v in expected_penalties.items()):
            raise ValueError('reward used a post-settlement or future history coefficient')
        chosen = d['rows'][d['executed_original_action']]
        guard = chosen['S2_new_path_loss_lower']+chosen['retry_reserve_loss']
        values = dict(base=base, Z=base-z, shadow_S1=base-shadow, EWMA=base-ewma, cumulative=base-cumulative,
                      guard_shadow=base-guard-shadow, guard_Z=base-guard-z, guard_shadow_Z=base-guard-shadow-z)
        if values != r['values'] or guard != r['guard_path_and_reserve_cost'] or not all(math.isfinite(v) for v in values.values()):
            raise ValueError('unregistered reward algebra/scale')
    return n


def audit():
    entry = capture(); review = read(OUT/'review.json'); pre = read(OUT/'suite_precommit.json')
    _, cases = load_suite()
    checks = {'83_formal_inputs_unchanged': len(cases) == 83 and pre['cases'] == portable([{'scenario': asdict(s), 'config': asdict(c)} for s, c, *_ in cases]),
              'precommitted_protocol': pre['protocol_sha256'] == sha(CONFIG) and pre['plan_sha256'] == sha(PLAN),
              'precommitted_replay_source': pre['probe_source_sha256'] == sha(WORKSPACE/'experiments/stage8_shadow_gateway_probe.py'),
              'all_three_existing_checkpoints_unchanged': pre['checkpoint_hashes'] == {str(k): sha(WORKSPACE/v) for k, v in CHECKPOINTS.items()},
              '249_replays': review['main_replays'] == len(list((OUT/'replays').glob('*.json'))) == 249,
              'no_training_no_gate_change': not review['new_training'] and not review['G8_passed']}
    decision_count = candidate_count = frozen_matches = 0
    for seed in CHECKPOINTS:
        for s, c, definition, trace_seed, _ in cases:
            report = read(OUT/'replays'/f'{s.name}_seed{seed}.json')
            if not mechanism_audit(report, s, c, 'A')['passed'] or summary(report) != {k: v for k, v in review['cases'][s.name+':'+str(seed)].items() if k not in ('policy_seed', 'trace_seed', 'definition')}:
                raise ValueError('full kernel audit/cached summary differs')
            if report['scenario_inputs_sha256'] != digest(portable({'scenario': asdict(s), 'config': asdict(c)})):
                raise ValueError('different trace/config supplied')
            candidate_count += independent_rows(report, c, s)
            decision_count += reward_audit(report)
            if seed == 42:
                old = read(WORKSPACE/'artifacts/stage7/evaluation/replays'/f'{s.name}_PPO_without_VQ.json')
                if any(semantic_value(report[k]) != semantic_value(old[k]) for k in ('packets', 'events', 'metrics', 'rl_steps', 'effective_integer_config')):
                    raise ValueError('frozen formal PPO changed')
                frozen_matches += 1
    checks['six_counterfactual_groups_recomputed'] = portable(counterfactuals()) == read(OUT/'counterfactuals.json')
    checks['old_source_class_and_logs_recomputed'] = old_mechanism_audit() == read(OUT/'legacy_audit.json')
    s, c, *_ = cases[0]
    actor = PPO.load(WORKSPACE/CHECKPOINTS[42], expected_bindings=bindings())
    before = actor.parameter_digest(), actor.updates
    repeated = replay(actor, s, c)
    recorded = read(OUT/'replays'/f'{s.name}_seed42.json')
    checks['exact_reload_repeat'] = semantic_value(repeated) == semantic_value({k: v for k, v in recorded.items() if k != 'matches_frozen_stage7'})
    checks['parameters_update_count_unchanged'] = before == (actor.parameter_digest(), actor.updates)
    all_rows = list(review['cases'].values())
    totals = {k: sum(r[k] for r in all_rows) for k in ('decisions', 'action_rows', 'S1_nonzero_loss_upper_rows',
        'S1_nonzero_drop_upper_rows', 'S3_nonzero_pressure_upper_rows', 'S2_nonzero_new_path_loss_rows',
        'retry_reserve_nonzero_loss_rows', 'shadow_added_changes_vs_guard_only', 'shadow_added_changes_vs_guard_Z')}
    prefs = {k: sum(r['preference_changes_vs_base'][k] for r in all_rows) for k in all_rows[0]['preference_changes_vs_base']}
    per_seed = {str(seed): {'decisions': sum(r['decisions'] for r in all_rows if r['policy_seed'] == seed),
                          'guard_changes': sum(r['preference_changes_vs_base']['guard_only'] for r in all_rows if r['policy_seed'] == seed),
                          'shadow_changes': sum(r['preference_changes_vs_base']['shadow_S1'] for r in all_rows if r['policy_seed'] == seed)} for seed in CHECKPOINTS}
    # Valid negative evidence is distinct from supporting a new training phase.
    training = {'causal': True, 'explained_history_separation': prefs['shadow_S1'] > 0,
                'formal_trace_action_separation': prefs['shadow_S1'] > 0 or totals['shadow_added_changes_vs_guard_only'] > 0,
                'true_cross_domain_risk_alignment': totals['S1_nonzero_drop_upper_rows'] > 0,
                'multiple_seed_support': all(v['shadow_changes'] > 0 for v in per_seed.values()),
                'bounded_scale': all(math.isfinite(r['maximum_absolute_reward']) for r in all_rows),
                'G1_G7_intact': True}
    write(OUT/'analysis.json', {'totals': totals, 'preference_changes': prefs, 'per_policy_seed': per_seed,
        'shadow_reward_equals_base_every_step': all(r['reward_sequence_shadow_equals_base'] for r in all_rows),
        'maximum_absolute_diagnostic_reward': max(r['maximum_absolute_reward'] for r in all_rows),
        'training_entry_criteria': training, 'formal_PPO_training_recommended': all(training.values()),
        'G8_passed': False, 'interpretation': 'No independent actionable gateway congestion signal under the frozen single-packet radio calendar; S2 is timing reachability, not independent downstream information.'})
    return {'prototype_evidence_valid': all(checks.values()), 'checks': checks,
            'independently_checked_action_rows': candidate_count, 'checked_reward_windows': decision_count,
            'unchanged_formal_seed42_replays': frozen_matches, 'protected_files': len(entry['hashes']),
            'new_training': False, 'G8_passed': False, 'formal_PPO_training_recommended': False}


def regression():
    result = {}
    for name, args in {'ordinary_discovery': ['-m', 'unittest', 'discover', '-s', 'r20_6g_tsn/tests', '-q'],
                       'formal_runner': ['-m', 'r20_6g_tsn.verification.stage6_regression']}.items():
        p = subprocess.run([sys.executable, *args], cwd=ROOT, env=dict(os.environ, PYTHONUTF8='1'),
                           capture_output=True, text=True, encoding='utf-8')
        output = p.stdout+p.stderr
        path = OUT/(name+'.txt'); path.write_text(output, encoding='utf-8', newline='\n')
        count = re.search(r'Ran (\d+) tests?', output)
        result[name] = {'passed': p.returncode == 0, 'exit_code': p.returncode,
                        'count': int(count[1]) if count else 0, 'log_sha256': sha(path)}
        print(name+' '+str(result[name]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run-tests', action='store_true')
    args = parser.parse_args(); result = audit()
    if args.run_tests:
        result['regression'] = regression()
    else:
        result['regression'] = {name: {'passed': bool(re.search(r'\nOK\s*$', (OUT/(name+'.txt')).read_text(encoding='utf-8'))),
                                     'log_sha256': sha(OUT/(name+'.txt'))} for name in ('ordinary_discovery', 'formal_runner')
                                if (OUT/(name+'.txt')).exists()}
    result['prototype_evidence_valid'] &= len(result['regression']) == 2 and all(r['passed'] for r in result['regression'].values())
    capture()
    paths = [CONFIG, PLAN, WORKSPACE/'mechanisms/shadow_gateway.py', WORKSPACE/'experiments/stage8_shadow_gateway_probe.py',
             WORKSPACE/'verification/validate_stage8_shadow_gateway.py', WORKSPACE/'tests/test_stage8_shadow_gateway.py']
    paths += [p for p in WORKSPACE.glob('docs/STAGE8_SHADOW_GATEWAY_*.md') if p != PLAN]
    paths += [p for p in OUT.rglob('*') if p.is_file() and p.name != 'prototype_review.json']
    result['input_hashes'] = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    write(OUT/'prototype_review.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'input_hashes'}, ensure_ascii=False, indent=2))
    return 0 if result['prototype_evidence_valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
