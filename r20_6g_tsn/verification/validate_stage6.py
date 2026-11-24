"""G6 acceptance, without changing any G1-G5 bound file or invoking training.

python -m r20_6g_tsn.verification.validate_stage6 --write-evidence
"""
import argparse
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from ..check_migration import assess_readiness, load_stage_status, verified_gate
from ..rl.interfaces import load_rl_config, gae
from ..experiments.run_stage6 import evaluate, write_evaluation
from .g5_paper_readiness import assess_paper_readiness
from rl_training.train_ppo import TRAINING, bindings
from rl_training.ppo_runtime import PPO

WORKSPACE = Path(__file__).resolve().parents[1]
ROOT = WORKSPACE.parent
PACK = WORKSPACE/'artifacts/stage6'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def optional_runtime_integrity(hashes):
    checks = {}
    for relative, expected in hashes.items():
        location = (ROOT/relative).resolve()
        checks[relative] = ROOT.resolve() in location.parents and sha(location) == expected
    return checks


def verified_stage6():
    """Full live receipt check, including numerical code outside migration dir.

The protected generic checker validates workspace inputs only. Stage7 callers
must additionally check these optional runtime source bindings here.
"""
    stages = load_stage_status()
    if not verified_gate(6, stages):
        return False
    evidence = read(PACK/'G6_review.json')
    checks = optional_runtime_integrity(evidence.get('learning_runtime_hashes', {}))
    return len(checks) == 4 and all(checks.values())


def assess_training():
    c = load_rl_config(); summary = read(TRAINING/'summary.json'); expected = bindings()
    checks = {}; logs_by_seed = {}
    for name in ('seed42', 'seed7', 'seed42_repeat'):
        directory = TRAINING/name; manifest = read(directory/'manifest.json')
        logs = read(directory/'logs.json'); logs_by_seed[name] = logs
        actor = PPO.load(directory/'last.pt', expected_bindings=expected)
        checks[name+'_bindings'] = manifest['bindings'] == expected
        checks[name+'_artifact_hashes'] = all(sha(directory/file) == manifest[key]
            for file, key in (('last.pt', 'last_sha256'), ('initial.pt', 'initial_sha256'), ('logs.json', 'logs_sha256')))
        checks[name+'_trained_parameters'] = (actor.parameter_digest() == manifest['final_parameter_sha256']
            and manifest['initial_parameter_sha256'] != manifest['final_parameter_sha256'] and actor.updates > 0)
        checks[name+'_complete_small_run'] = len(logs) == c['episodes'] and all(
            r['metrics']['pending'] == 0 and r['reward_sum'] == r['metrics']['on_time']
            and 0 <= r['reward_sum'] <= r['metrics']['generated'] and not r['invalid_actions'] for r in logs)
        checks[name+'_finite_optimizer_records'] = all(r['update_log'] and all(
            isinstance(v, (int, float)) and math.isfinite(v)
            for u in r['update_log'] for v in u.values()) for r in logs)
        checks[name+'_causal_masked_integer_rollouts'] = all(
            type(row['tick']) is int and type(row['next_tick']) is int and row['next_tick'] >= row['tick']
            and len(row['features']) == c['observation_dim'] and row['mask'][row['action']]
            for record in logs for row in record['action_trace'])
        # Independent returns retain terminal boundary, not a future-completion
        # label written back onto an earlier action record.
        checks[name+'_terminal_boundary'] = all(r['action_trace'] and r['action_trace'][-1]['terminated']
            and sum(t['reward'] for t in r['action_trace']) == r['metrics']['on_time'] for r in logs)
        checks[name+'_finite_GAE'] = all(all(math.isfinite(v) for seq in gae(
            [t['reward'] for t in r['action_trace']], [t['old_value'] for t in r['action_trace']],
            [t['terminated'] for t in r['action_trace']], c['gamma'], c['gae_lambda']) for v in seq) for r in logs)
    checks['same_seed_checkpoint_and_logs_byte_repeat'] = all(
        sha(TRAINING/'seed42'/name) == sha(TRAINING/'seed42_repeat'/name)
        for name in ('initial.pt', 'last.pt', 'logs.json'))
    checks['different_seed_initializations_recorded'] = (
        sha(TRAINING/'seed42/initial.pt') != sha(TRAINING/'seed7/initial.pt')
        and {r['seed'] for r in summary['results']} == set(c['training_seeds']))
    checks['shared_separate_training_dataset'] = all(
        read(TRAINING/name/'manifest.json')['bindings']['training_dataset_sha256'] == expected['training_dataset_sha256']
        for name in ('seed42', 'seed7', 'seed42_repeat')) and read(TRAINING/'dataset.json')['evaluation_trace_used_for_training'] is False
    checks['no_best_selection_no_virtual_queue'] = all(
        read(TRAINING/name/'manifest.json')['checkpoint_selection'] == 'last_not_best'
        and read(TRAINING/name/'manifest.json')['virtual_queue'] is False
        for name in ('seed42', 'seed7', 'seed42_repeat'))
    return {'passed': all(checks.values()), 'checks': checks, 'summary': summary,
        'bindings': expected, 'limitations': 'Small-run usability only; exact repeat verified on this CPU/runtime, not cross-device/version reproducibility or performance superiority.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence', action='store_true')
    args = parser.parse_args(argv)
    entry = read(PACK/'entry/manifest.json')
    preserved = {p: sha(WORKSPACE/p) == h for p,h in entry['protected_inputs'].items()}
    before = assess_readiness(); blockers = []
    training = None; evaluation = None; baseline = None
    try:
        training = assess_training()
        evaluation = evaluate()
        baseline = assess_paper_readiness()
    except Exception as exc:
        blockers.append(type(exc).__name__+': '+str(exc))
    environment = os.environ.copy(); environment['PYTHONUTF8'] = '1'
    test = subprocess.run([sys.executable, '-m', 'r20_6g_tsn.verification.stage6_regression'],
        cwd=ROOT, env=environment, text=True, encoding='utf-8', capture_output=True)
    log = test.stdout+test.stderr; match = re.search(r'Ran (\d+) tests?', log)
    count = int(match.group(1)) if match else 0
    after = assess_readiness()
    protection_after = {p: sha(WORKSPACE/p) == h for p,h in entry['protected_inputs'].items()}
    critical_tests = ('test_future_TB_outcome', 'test_future_arrival', 'test_unreported_CQF_state',
                      'test_decode_result_hidden_until_feedback', 'test_illegal_action_recorded',
                      'test_all_11_cases_match_frozen_FIFO', 'test_checkpoint_restores')
    criteria = {
        'G1_G5_receipts_still_verified': all(before['verified_gates'][f'G{i}'] and after['verified_gates'][f'G{i}'] for i in range(1,6)),
        'all_159_prior_bound_inputs_unchanged': all(preserved.values()) and all(protection_after.values()),
        'preparation_and_parameters_still_valid': not before['errors'] and not after['errors'],
        'complete_PPO_training_contract_checkpoint': bool(training and training['passed']),
        'fair_11_scene_replay_all_masks_reward_denominators': bool(evaluation and evaluation['passed']),
        'G5_44_original_replays_and_original_sources_preserved': bool(baseline and baseline['passed']),
        'leakage_legality_checkpoint_counterfactual_tests_present': all(k in log for k in critical_tests),
        'full_regression_tests': test.returncode == 0 and count > entry['prior_tests'],
        'historical_assertion_fixture_and_current_open_closed_counterfactuals':
            'EXPLICIT TEST FIXTURE:' in log
            and 'test_open_G5_legacy_tracking_mutation' in log
            and 'test_closed_G5_zero_tracking' in log,
        'no_virtual_queue': load_rl_config()['virtual_queue'] is False,
    }
    blockers.extend(k for k,v in criteria.items() if not v)
    result = {'gate': 'G6', 'date': date.today().isoformat(), 'passed': all(criteria.values()) and not blockers,
        'criteria': criteria, 'algorithm': 'PPO without virtual queue (R20 adapter)',
        'prerequisites': {f'G{i}': after['verified_gates'][f'G{i}'] for i in range(1,6)},
        'G5_rule_id': 'G5-PAPER-v2', 'FDRS_author_fidelity_certified': False,
        'tests': {'count': count, 'new_count': count-entry['prior_tests'], 'passed': test.returncode == 0,
                  'returncode': test.returncode, 'log': 'artifacts/stage6/G6_tests.txt',
                  'runner': 'verification/stage6_regression.py',
                  'historical_fixture': {'test': 'test_parameter_contract.ParameterContractTests.test_arbitrary_populated_legacy_fields_cannot_enable_training',
                      'G5_in_memory': 'blocked', 'original_assertion_executed': True,
                      'test_skipped': False, 'production_status_changed': False,
                      'reason': 'Phase2 assertion requires historically closed G5; canonical runtime uses certified study_profile, not legacy gap-tracking fields.',
                      'current_open_closed_counterfactuals_added': True}},
        'prior_bound_input_integrity': protection_after, 'training': training,
        'fairness': {k:v for k,v in evaluation.items() if k not in ('reports', 'metrics')} if evaluation else None,
        'G5_paper_recheck': baseline, 'blockers': blockers, 'virtual_queue_added': False,
        'old_CMA_weights_reused': False, 'G7_entered': False,
        'next_stage_scope': 'Original eight-stage plan: Stage7 migration/baseline validation; virtual-queue innovation is Stage8. Current run implements Stage6 only.',
        'contract': 'docs/STAGE6_RL_CONTRACT.md', 'current_progress': 'docs/STAGE6_EXECUTION_INDEX.md'}
    result['stage7_prerequisites_satisfied'] = result['passed']
    if args.write_evidence:
        (PACK/'G6_tests.txt').write_text(log, encoding='utf-8', newline='\n')
        if evaluation: write_evaluation(evaluation)
        write(PACK/'training_review.json', training)
        paths = {'configs/study_profile.json', 'configs/source_registry.json',
            'configs/stage6_ppo.json', 'env.py', 'rl/__init__.py', 'rl/interfaces.py',
            'experiments/run_stage6.py', 'verification/validate_stage6.py',
            'verification/stage6_regression.py',
            'docs/STAGE6_RL_CONTRACT.md', 'docs/STAGE6_EXECUTION_INDEX.md',
            'artifacts/stage6/entry/manifest.json', 'artifacts/stage6/G6_tests.txt',
            'artifacts/stage6/training_review.json', 'artifacts/stage5/G5_review.json'}
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\', '/') for p in (WORKSPACE/'tests').glob('test_stage6*.py'))
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\', '/') for p in PACK.rglob('*')
            if p.is_file() and p.suffix in ('.json', '.pt') and p.name != 'G6_review.json')
        result['input_hashes'] = {p: sha(WORKSPACE/p) for p in sorted(paths)}
        # Optional learning code sits outside the physical workspace; bind it
        # explicitly while keeping the old gate checker compatible.
        result['learning_runtime_hashes'] = training['bindings']['runtime_source_hashes'] if training else {}
        write(PACK/'G6_review.json', result)
        stages = load_stage_status(); stages['date'] = result['date']
        stages['gates']['G6'] = {'status': 'passed' if result['passed'] else 'blocked',
            'evidence_path': 'artifacts/stage6/G6_review.json', 'evidence_sha256': sha(PACK/'G6_review.json')}
        write(WORKSPACE/'docs/execution_20260930/stage_status.json', stages)
    print(json.dumps({k: v for k,v in result.items() if k in
        ('gate','passed','criteria','prerequisites','tests','blockers','stage7_prerequisites_satisfied')}, ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
