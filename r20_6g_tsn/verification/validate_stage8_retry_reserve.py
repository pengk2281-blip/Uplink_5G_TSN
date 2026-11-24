"""Certify the retry-reserve diagnostic evidence; never certify/open G8."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
import json
import os
import re
import subprocess
import sys

from ..experiments.stage8_retry_reserve_probe import (
    OUT, CONFIG, PRIOR, DIAG_CONFIG, capture, run_rule, extra_cases,
    HISTORY_PATTERNS, history_scenario, history_counterexamples)
from ..experiments.stage8_diagnostics import diagnostic_cases
from ..experiments.stage8_reachability_debt_probe import (
    metric_summary, trace_oracle, missed_attribution)
from ..experiments.run_stage7 import portable, digest
from ..experiments.run_stage8 import normalized, mechanism_audit
from ..mechanisms.retry_reserve import RULES
from ..model.config import load_model_config
from .stage7_integrity import ROOT, WORKSPACE, sha, write


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def selected(report):
    return [(r['tick'], r['candidate_ids'][r['action']-1] if r['action'] else None)
            for r in report['rl_steps']]


def independent_decision_audit(report, config):
    """Reconstruct past-only inputs from logs; do not call policy/guard helpers.

    Full packet/outcome logs are available OFFLINE. This checker deliberately
    reads only specs, ready transitions and attempts strictly before the current
    choice, plus settlements already reported. Outcome values are never used.
    """
    checked = 0
    for step, decision in zip(report['rl_steps'], report['retry_reserve_decisions']):
        tick, costs = step['tick'], []
        if decision['tick'] != tick or decision['action'] != step['action']:
            raise ValueError('decision log does not match executed action')
        if step['candidate_ids'] != [p['packet_id'] for p in decision['candidates']]:
            raise ValueError('candidate identity/order mismatch')
        z, ewma = defaultdict(Fraction), defaultdict(Fraction)
        counts, misses = defaultdict(int), defaultdict(int)
        for row in report['proxy_settlements']:
            if row['reported_at_tick'] > tick:
                continue
            if row['deadline_tick'] > tick:
                raise ValueError('history was reported before its deadline')
            f, n, m = row['flow_id'], row['N'], row['M']
            z[f] = max(Fraction(0), z[f]+m-Fraction(n, 10))
            ewma[f] += (1-Fraction(3, 4)**n)*(Fraction(m, n)-ewma[f])
            counts[f] += n
            misses[f] += m
        for index, row in enumerate(decision['candidates']):
            packet = report['packets'][row['packet_id']]
            spec = packet['spec']
            deadline = spec['generation_tick']+spec['deadline_duration_ticks']
            attempt_count = sum(a['tx_start_tick'] < tick for a in packet['attempts'])
            ready = max(h['tick'] for h in packet['state_history']
                        if h['after'] == 'ready' and h['tick'] <= tick)
            remaining = config.max_attempts-attempt_count
            slots = []
            pdu = (spec['payload_bytes']+config.radio_overhead_bytes)*8
            for cycle in range(tick//config.calendar_period_ticks,
                               deadline//config.calendar_period_ticks+1):
                for window in config.windows:
                    start = cycle*config.calendar_period_ticks+window.start_tick
                    end = cycle*config.calendar_period_ticks+window.end_tick
                    entry = end+config.decode_ticks+config.forwarding_ticks
                    # Strict boundary admission + one CQF service cycle.
                    delivery = config.cqf_phase_ticks+(
                        (entry-config.cqf_phase_ticks)//config.cqf_cycle_ticks+2)*config.cqf_cycle_ticks
                    if (remaining > 0 and max(tick, ready) <= start <= deadline
                            and window.budget_bits >= pdu and delivery <= deadline):
                        slots.append((start, end))
            pairs = []
            if remaining >= 2:
                for start, end in slots:
                    retry_ready = end+config.decode_ticks+config.feedback_ticks+config.preparation_ticks
                    pairs += [(start, nxt) for nxt, _ in slots if nxt >= retry_ready]
            h = 2 if pairs else int(bool(slots))
            later_slots = [a for a, _ in slots if a > tick]
            later_pairs = [p for p in pairs if p[0] > tick]
            skipped = 2 if later_pairs else int(bool(later_slots))
            tier = 0 if h > 0 and skipped == 0 else 1 if h == 2 and skipped < 2 else 2
            expected = {'remaining_attempt_budget': remaining,
                        'nominal_slots': [a for a, _ in slots],
                        'legal_one_failure_pairs': portable(pairs),
                        'H_now': h, 'H_skip': skipped, 'tier': tier}
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError('independent integer-time retry chain differs: '+repr(expected))
            f, rule = spec['flow_id'], report['retry_reserve_rule']
            score = (z[f] if rule == 'P3R' else ewma[f] if rule == 'HR_EWMA' else
                     Fraction(misses[f], counts[f]) if rule == 'HR_cumulative' and counts[f] else Fraction(0))
            if Fraction(row['history_score']) != score:
                raise ValueError('decision used different/future history')
            costs.append(((tier, -score, deadline, spec['packet_id']), index+1))
            checked += 1
        if decision['action'] != (min(costs)[1] if costs else 0):
            raise ValueError('executed action differs from predeclared lexicographic rule')
    if len(report['rl_steps']) != len(report['retry_reserve_decisions']):
        raise ValueError('missing decision log')
    return checked


def analyse(review, reports):
    cases = review['cases']
    keys = list(next(iter(cases.values()))['results'])
    pairs = [('P1R', 'P1_reachability'), ('P1R', 'EDF'),
             ('P3R', 'P3_reachability_debt'), ('P3R', 'P1R'),
             ('P3R', 'HR_EWMA'), ('P3R', 'HR_cumulative')]
    comparisons = {}
    for a, b in pairs:
        comparisons[a+' vs '+b] = {
            'exact_selected_packet_trace_matches': sum(selected(reports[n][a]) == selected(reports[n][b]) for n in cases),
            'all_per_flow_counts_match': all(c['results'][a]['per_flow'] == c['results'][b]['per_flow'] for c in cases.values()),
            'on_time_delta_each_case': {n: c['results'][a]['metrics']['on_time']-c['results'][b]['metrics']['on_time'] for n, c in cases.items()},
            'worst_flow_miss_delta_each_case': {n: c['results'][a]['worst_flow_miss_ratio']-c['results'][b]['worst_flow_miss_ratio'] for n, c in cases.items()},
            'different_action_cases': [n for n in cases if selected(reports[n][a]) != selected(reports[n][b])]}
    name = 'mixed_deadline_pressure_401'
    new = reports[name]['P3R']
    changes = {}
    for control in ('EDF', 'P3_reachability_debt'):
        old = reports[name][control]
        changes[control] = {
            'recovered_packet_ids': [p for p in new['packets'] if new['packets'][p]['on_time'] and not old['packets'][p]['on_time']],
            'lost_packet_ids': [p for p in new['packets'] if old['packets'][p]['on_time'] and not new['packets'][p]['on_time']]}
    chain_examples = []
    old = reports[name]['P3_reachability_debt']
    for pid in ('b011:f0', 'b014:f0'):
        p = new['packets'][pid]
        start = p['first_tx_tick']
        d = next(x for x in new['retry_reserve_decisions'] if x['tick'] == start)
        chain_examples.append({'packet_id': pid, 'generation_tick': p['spec']['generation_tick'],
            'critical_decision': d, 'old_attempts': old['packets'][pid]['attempts'],
            'new_attempts': p['attempts'], 'CQF_enqueue_tick': p['cqf_enqueue_tick'],
            'CQF_service_tick': p['cqf_service_tick'], 'delivery_tick': p['delivery_tick'],
            'deadline_tick': p['spec']['generation_tick']+p['spec']['deadline_duration_ticks']})
    return {'generated_per_method': sum(c['results']['EDF']['metrics']['generated'] for c in cases.values()),
            'on_time_totals': {k: sum(c['results'][k]['metrics']['on_time'] for c in cases.values()) for k in keys},
            'comparisons': comparisons, 'mixed401_packet_changes': changes,
            'mixed401_retry_reserve_chains': chain_examples,
            'history_counterexamples': review['history_counterexamples'],
            'extra_counterexamples': review['extra_counterexamples'],
            'VQ_independent_increment_demonstrated': False,
            'formal_PPO_training_recommended': False, 'G8_passed': False,
            'interpretation': 'Retry reserve repairs the old mixed-deadline debt counterexample; ordinary history statistics match its main-suite improvements. Pure guard has no throughput increment over EDF on this suite. Unequal arrival counts expose debt amount versus violation-rate objective mismatch.'}


def audit():
    entry, review, suite = capture(), read(OUT/'review.json'), read(OUT/'suite_precommit.json')
    cases = diagnostic_cases(read(DIAG_CONFIG))
    old_suite = read(PRIOR/'suite.json')
    expected_inputs = portable([{'scenario': asdict(s), 'config': asdict(c)} for s, c, _, _ in cases])
    config = load_model_config()
    checks = {'24_original_cases_unchanged': len(cases) == len(review['cases']) == 24 and suite['cases'] == old_suite['cases'] == expected_inputs,
              '96_new_main_replays': review['new_main_replays'] == len(list((OUT/'replays').glob('*.json'))) == 96,
              '168_unchanged_control_references': review['reused_control_references'] == 168,
              'G1_G7_preserved': review['G1_G7_verified'],
              'no_training_or_gate_change': not review['new_training'] and not review['G8_passed'],
              'new_inputs_match_precommit': suite['extra_cases'] == portable([asdict(s) for s in extra_cases(config)]) and
                suite['history_cases'] == portable([asdict(history_scenario(p, left, n)) for n, p in HISTORY_PATTERNS.items() for left in (True, False)])}
    reports, checked = {}, 0
    for s, c, _, _ in cases:
        oracle = trace_oracle(s, c)
        if oracle != review['cases'][s.name]['oracle']:
            raise ValueError('offline oracle changed')
        reports[s.name] = {}
        for key, row in review['cases'][s.name]['results'].items():
            path = OUT/'replays'/f'{s.name}_{key}.json' if key in RULES else ROOT/row['source_path']
            if key not in RULES and sha(path) != row['source_sha256']:
                raise ValueError('old control changed')
            report = read(path)
            reports[s.name][key] = report
            if not mechanism_audit(report, s, c, 'A' if key.startswith('P0:') else 'B')['passed']:
                raise ValueError('shared kernel/denominator/action/causality audit failed')
            summary = {k: v for k, v in row.items() if k not in ('source_path', 'source_sha256', 'attribution')}
            if metric_summary(report, s) != summary:
                raise ValueError('cached metrics differ from full event replay')
            if report['metrics']['on_time'] > oracle['trace_oracle_max_on_time']:
                raise ValueError('offline capacity bound exceeded')
            if key in RULES:
                if report['scenario_inputs_sha256'] != digest(portable({'scenario': asdict(s), 'config': asdict(c)})):
                    raise ValueError('different inputs across methods')
                if missed_attribution(report, oracle) != row['attribution']:
                    raise ValueError('offline miss attribution mismatch')
                checked += independent_decision_audit(report, c)
    # Small counterfactuals are recomputed, never used to train or tune.
    checks['six_history_cases_recomputed'] = portable(history_counterexamples(config)) == review['history_counterexamples']
    checks['six_identical_instantaneous_states'] = all(v['identical_instantaneous_31_tick_ids_mask'] for v in review['history_counterexamples'].values())
    for s in extra_cases(config):
        for action in range(3):
            r = read(OUT/'extra_replays'/f'{s.name}_action{action}.json')
            if not mechanism_audit(r, s, config, 'B')['passed'] or metric_summary(r, s) != review['extra_counterexamples'][s.name]['branches'][str(action)]:
                raise ValueError('extra causal branch/metrics mismatch')
    checks['nine_counterexample_branches_audited'] = len(list((OUT/'extra_replays').glob('*.json'))) == 9
    s, c, _, _ = next(x for x in cases if x[0].name == 'mixed_deadline_pressure_401')
    checks['mixed401_exact_repeat'] = normalized(portable(run_rule(s, c, 'P3R'))) == normalized(reports[s.name]['P3R'])
    write(OUT/'analysis.json', analyse(review, reports))
    return {'prototype_evidence_valid': all(checks.values()), 'checks': checks,
            'independently_checked_candidate_profiles': checked,
            'protected_files': len(entry['hashes']), 'new_training': False, 'G8_passed': False}


def regression():
    result = {}
    commands = {'ordinary_discovery': [sys.executable, '-m', 'unittest', 'discover', '-s', 'r20_6g_tsn/tests', '-q'],
                'formal_runner': [sys.executable, '-m', 'r20_6g_tsn.verification.stage6_regression']}
    for name, command in commands.items():
        p = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONUTF8='1'),
                           capture_output=True, text=True, encoding='utf-8')
        output = p.stdout+p.stderr
        path = OUT/(name+'.txt')
        path.write_text(output, encoding='utf-8', newline='\n')
        count = re.search(r'Ran (\d+) tests?', output)
        result[name] = {'passed': p.returncode == 0, 'exit_code': p.returncode,
                        'count': int(count[1]) if count else 0, 'log_sha256': sha(path)}
        print(name+' '+str(result[name]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-tests', action='store_true')
    args = parser.parse_args()
    result = audit()
    if args.run_tests:
        result['regression'] = regression()
    else:
        for name in ('ordinary_discovery', 'formal_runner'):
            path = OUT/(name+'.txt')
            if path.exists():
                text = path.read_text(encoding='utf-8')
                count = re.search(r'Ran (\d+) tests?', text)
                result.setdefault('regression', {})[name] = {
                    'passed': bool(re.search(r'\nOK\s*$', text)),
                    'count': int(count[1]) if count else 0, 'log_sha256': sha(path)}
    result['prototype_evidence_valid'] &= len(result.get('regression', {})) == 2 and all(v['passed'] for v in result.get('regression', {}).values())
    capture()
    paths = [CONFIG, WORKSPACE/'mechanisms/retry_reserve.py',
             WORKSPACE/'experiments/stage8_retry_reserve_probe.py',
             WORKSPACE/'tests/test_stage8_retry_reserve.py',
             WORKSPACE/'verification/validate_stage8_retry_reserve.py',
             WORKSPACE/'docs/STAGE8_RETRY_RESERVE_PLAN.md',
             WORKSPACE/'docs/STAGE8_RETRY_RESERVE_RESULTS.md']
    paths += [p for p in OUT.rglob('*') if p.is_file() and p.name != 'prototype_review.json']
    result['input_hashes'] = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    write(OUT/'prototype_review.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'input_hashes'}, ensure_ascii=False, indent=2))
    return 0 if result['prototype_evidence_valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
