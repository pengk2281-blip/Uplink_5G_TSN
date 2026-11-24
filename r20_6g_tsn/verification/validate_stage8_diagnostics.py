"""Certify a diagnosis, not G8 research success; retain every old binding."""
import argparse
import json
import os
import re
import subprocess
import sys

from ..experiments.stage8_diagnostics import OUT, CONFIG, capture
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write


def regression():
    environment = dict(os.environ, PYTHONUTF8='1')
    commands = {
        'ordinary_discovery': [sys.executable, '-m', 'unittest', 'discover', '-s', 'r20_6g_tsn/tests', '-q'],
        'formal_runner': [sys.executable, '-m', 'r20_6g_tsn.verification.stage6_regression']}
    result = {}
    for name, command in commands.items():
        p = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                           text=True, encoding='utf-8')
        output = p.stdout+p.stderr
        path = OUT/(name+'.txt')
        path.write_text(output, encoding='utf-8', newline='\n')
        match = re.search(r'Ran (\d+) tests?', output)
        result[name] = {'passed': p.returncode == 0, 'count': int(match[1]) if match else 0,
                        'exit_code': p.returncode, 'log_sha256': sha(path)}
        print(name+' '+str(result[name]), flush=True)
    return result


def audit():
    entry = capture()
    r = json.loads((OUT/'review.json').read_text(encoding='utf-8'))
    cases = r['diagnostic_replays']
    files = list((OUT/'replays').glob('*.json'))
    checks = {'all_old_artifacts_exact': True, 'G1_G7_verified': r['G1_G7_verified_after'],
              '24_predeclared_cases': len(cases) == 24,
              '408_shared_kernel_replays': len(files) == 408 and all(len(c['results']) == 17 for c in cases.values()),
              'no_training_or_gate_change': not r['new_training'] and not r['G8_rule_modified'] and not r['G8_passed'],
              'static_features_independent_reconstruction': not r['feature_audit']['mismatches'],
              'same_instant_different_history': r['identifiability']['identical_instantaneous_31_mask_ids_tick'],
              'objective_specific_optimal_actions': r['identifiability']['different_optimal_action_for_worst_debt'] and not r['identifiability']['different_optimal_action_for_base_reward']}
    clocks = denominators = legal = True
    for path in files:
        v = json.loads(path.read_text(encoding='utf-8'))
        m = v['metrics']
        denominators &= m['on_time']+m['not_on_time'] == m['generated'] == v['proxy_packet_count']
        clocks &= all(type(e['tick']) is int for e in v['events'])
        legal &= not v['invalid_rl_actions']
    checks.update(all_generated_denominators=denominators, integer_event_times=clocks, no_invalid_actions=legal)
    return {'diagnosis_evidence_valid': all(checks.values()), 'checks': checks,
            'G8_passed': False, 'old_bound_files': len(entry['hashes']),
            'research_position': 'Current C is auxiliary; direct debt control is a conditional prototype, not a validated new RL method.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-tests', action='store_true')
    args = p.parse_args()
    r = audit()
    if args.run_tests:
        r['regression'] = regression()
        r['diagnosis_evidence_valid'] &= all(v['passed'] for v in r['regression'].values())
    # Recheck frozen inputs after test execution, then bind the new evidence.
    capture()
    paths = [CONFIG, WORKSPACE/'experiments/stage8_diagnostics.py',
             WORKSPACE/'tests/test_stage8_diagnostics.py', WORKSPACE/'verification/validate_stage8_diagnostics.py',
             WORKSPACE/'docs/STAGE8_DIAGNOSTIC_PLAN.md', WORKSPACE/'docs/STAGE8_MECHANISM_DIAGNOSIS.md']
    paths += [f for f in OUT.rglob('*') if f.is_file() and f.name != 'diagnostic_review.json']
    r['input_hashes'] = {f.relative_to(ROOT).as_posix(): sha(f) for f in paths}
    write(OUT/'diagnostic_review.json', r)
    print(json.dumps({k: v for k, v in r.items() if k != 'input_hashes'}, ensure_ascii=False, indent=2))
    return 0 if r['diagnosis_evidence_valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
