"""Certify mechanism evidence (including negative results), never open G8."""
import argparse
from dataclasses import asdict
import json
import os
import re
import subprocess
import sys

from ..experiments.stage8_reachability_debt_probe import (
    OUT, CONFIG, PRIOR, PRIOR_CONFIG, capture, metric_summary, missed_attribution,
    trace_oracle, run_rule)
from ..experiments.stage8_diagnostics import diagnostic_cases
from ..experiments.run_stage7 import digest, portable
from ..experiments.run_stage8 import normalized, mechanism_audit
from ..mechanisms.reachability_debt import RULES
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write


def selected(report):
    return [(r['tick'], r['candidate_ids'][r['action']-1] if r['action'] else None)
            for r in report['rl_steps']]


def analysis(review, reports):
    cases = review['cases']
    keys = list(next(iter(cases.values()))['results'])
    totals = {key: sum(c['results'][key]['metrics']['on_time'] for c in cases.values()) for key in keys}
    pairs = [('P3_reachability_debt', 'P2_debt'), ('P1_reachability', 'EDF'),
             ('P3_reachability_debt', 'H_cumulative_guard'), ('P3_reachability_debt', 'H_ewma_guard')]
    comparisons = {}
    for a, b in pairs:
        comparisons[a+' vs '+b] = {
            'exact_selected_packet_trace_matches': sum(selected(reports[n][a]) == selected(reports[n][b]) for n in cases),
            'on_time_delta_each_case': {n: c['results'][a]['metrics']['on_time']-c['results'][b]['metrics']['on_time'] for n, c in cases.items()},
            'worst_flow_miss_delta_each_case': {n: c['results'][a]['worst_flow_miss_ratio']-c['results'][b]['worst_flow_miss_ratio'] for n, c in cases.items()}}
    g = reports['mixed_deadline_pressure_401']['P3_reachability_debt']
    e = reports['mixed_deadline_pressure_401']['EDF']
    counterexample = []
    for pid in ('b011:f0', 'b014:f0'):
        gp, ep = g['packets'][pid], e['packets'][pid]
        first_tick = ep['first_tx_tick']
        choice = next(r for r in g['prototype_decisions'] if r['tick'] == first_tick)
        counterexample.append({'packet_id': pid, 'earlier_critical_decision': choice,
            'EDF_attempts': ep['attempts'], 'EDF_delivery': ep['delivery_tick'], 'EDF_on_time': ep['on_time'],
            'P3_attempts': gp['attempts'], 'P3_delivery': gp['delivery_tick'], 'P3_on_time': gp['on_time'],
            'explanation': 'Nominal success remains feasible on the next UL, so the single-success last-opportunity guard stays off. Deferral consumes the retry reserve. No future failure was known to the online rule.'})
    return {'total_generated_per_method': sum(c['results']['EDF']['metrics']['generated'] for c in cases.values()),
            'total_on_time': totals, 'comparisons': comparisons, 'mixed401_counterexample': counterexample,
            'research_checks_not_gate_changes': {
                'P3_improves_over_P2': totals['P3_reachability_debt'] > totals['P2_debt'],
                'mixed_deadline_deficit_repaired': cases['mixed_deadline_pressure_401']['results']['P3_reachability_debt']['metrics']['on_time'] >= 91,
                'P3_no_per_case_throughput_regression_against_P1': all(c['results']['P3_reachability_debt']['metrics']['on_time'] >= c['results']['P1_reachability']['metrics']['on_time'] for c in cases.values()),
                'P3_independent_value_over_history_stats': False},
            'formal_RL_training_recommended': False, 'G8_passed': False,
            'position': 'History is decision-relevant for flow fairness. This single-success guard/debt combination is not supported as a new core RL method; preserve its negative counterexample and history-stat controls.'}


def audit():
    entry = capture()
    review = json.loads((OUT/'review.json').read_text(encoding='utf-8'))
    old_suite = json.loads((PRIOR/'suite.json').read_text(encoding='utf-8'))
    old_by_name = {r['scenario']['name']: r for r in old_suite['cases']}
    cases = diagnostic_cases(json.loads(PRIOR_CONFIG.read_text(encoding='utf-8')))
    checks = {'24_original_cases': len(cases) == len(review['cases']) == 24,
              '168_new_rule_replays': review['new_kernel_replays'] == 168 and len(list((OUT/'replays').glob('*.json'))) == 168,
              '72_frozen_PPO_references': review['reused_frozen_PPO_replays'] == 72,
              'G1_G7_preserved': review['G1_G7_verified'],
              'no_training_gate_or_protocol_change': not review['new_training'] and not review['G8_passed'] and not review['G8_rule_changed'],
              'four_same_state_objective_counterexamples': len(review['identifiability']) == 4 and all(
                  c['instantaneous_31_ids_mask_tick_equal'] and c['throughput_optimal_set_equal'] and c['fairness_optimal_set_differs']
                  for c in review['identifiability'].values())}
    reports = {}
    for s, c, _, _ in cases:
        old = old_by_name[s.name]
        if portable(asdict(s)) != old['scenario'] or portable(asdict(c)) != old['config']:
            raise ValueError('diagnostic traffic/outcome/config no longer matches certified PPO references')
        oracle = trace_oracle(s, c)
        if oracle != review['cases'][s.name]['oracle']:
            raise ValueError('offline bound changed')
        reports[s.name] = {}
        for key, row in review['cases'][s.name]['results'].items():
            if key.startswith('P0:'):
                path = ROOT/row['reused_frozen_report']
                if sha(path) != row['sha256']:
                    raise ValueError('PPO reference changed')
                report = json.loads(path.read_text(encoding='utf-8'))
                variant = 'A'
            else:
                path = OUT/'replays'/f'{s.name}_{key}.json'
                report = json.loads(path.read_text(encoding='utf-8'))
                variant = 'B'
                if report['scenario_inputs_sha256'] != digest(portable({'scenario': asdict(s), 'config': asdict(c)})):
                    raise ValueError('different physical inputs across rules')
                reports[s.name][key] = report
            if not mechanism_audit(report, s, c, variant)['passed']:
                raise ValueError('physics, denominator, action or debt audit failed')
            if metric_summary(report, s) != {k: v for k, v in row.items() if k not in ('attribution', 'sha256', 'reused_frozen_report')}:
                raise ValueError('metrics evidence mismatch')
            if missed_attribution(report, oracle) != row['attribution']:
                raise ValueError('attribution changed')
            if report['metrics']['on_time'] > oracle['trace_oracle_max_on_time']:
                raise ValueError('oracle bound exceeded')
        checks[s.name+'_P2_previous_negative_control'] = review['cases'][s.name]['P2_matches_prior_packet_records']
    # One repeat is sufficient for this new deterministic plumbing; frozen PPO
    # repeat evidence is inherited, not represented as newly executed training.
    s, c, _, _ = next(x for x in cases if x[0].name == 'mixed_deadline_pressure_401')
    repeated = portable(run_rule(s, c, 'P3_reachability_debt'))
    original = dict(reports[s.name]['P3_reachability_debt'])
    original.pop('scenario_inputs_sha256')
    checks['P3_exact_repeat_mixed401'] = normalized(original) == normalized(repeated)
    write(OUT/'analysis.json', analysis(review, reports))
    return {'prototype_evidence_valid': all(checks.values()), 'checks': checks,
            'G8_passed': False, 'new_training': False, 'old_bound_files': len(entry['hashes'])}


def regression():
    environment = dict(os.environ, PYTHONUTF8='1')
    commands = {'ordinary_discovery': [sys.executable, '-m', 'unittest', 'discover', '-s', 'r20_6g_tsn/tests', '-q'],
                'formal_runner': [sys.executable, '-m', 'r20_6g_tsn.verification.stage6_regression']}
    result = {}
    for name, command in commands.items():
        p = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, encoding='utf-8')
        output = p.stdout+p.stderr
        path = OUT/(name+'.txt')
        path.write_text(output, encoding='utf-8', newline='\n')
        count = re.search(r'Ran (\d+) tests?', output)
        result[name] = {'passed': p.returncode == 0, 'count': int(count[1]) if count else 0,
                        'exit_code': p.returncode, 'log_sha256': sha(path)}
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
        # Never discard a previous regression certificate in a later final hash binding.
        for name in ('ordinary_discovery', 'formal_runner'):
            path = OUT/(name+'.txt')
            if path.exists():
                content = path.read_text(encoding='utf-8')
                count = re.search(r'Ran (\d+) tests?', content)
                result.setdefault('regression', {})[name] = {
                    'passed': bool(re.search(r'\nOK\s*$', content)),
                    'count': int(count[1]) if count else 0, 'log_sha256': sha(path)}
    result['prototype_evidence_valid'] &= len(result.get('regression', {})) == 2 and all(v['passed'] for v in result.get('regression', {}).values())
    capture()
    paths = [CONFIG, WORKSPACE/'mechanisms/reachability_debt.py',
             WORKSPACE/'experiments/stage8_reachability_debt_probe.py',
             WORKSPACE/'tests/test_stage8_reachability_debt.py',
             WORKSPACE/'verification/validate_stage8_reachability_debt.py',
             WORKSPACE/'docs/STAGE8_REACHABILITY_DEBT_PLAN.md',
             WORKSPACE/'docs/STAGE8_REACHABILITY_DEBT_RESULTS.md']
    paths += [p for p in OUT.rglob('*') if p.is_file() and p.name != 'prototype_review.json']
    result['input_hashes'] = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    write(OUT/'prototype_review.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'input_hashes'}, ensure_ascii=False, indent=2))
    return 0 if result['prototype_evidence_valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
