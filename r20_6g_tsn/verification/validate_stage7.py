"""G7: ordinary discovery, prior models, shared replays, stability and freeze.

No historical artifact is overwritten. Only current stage_status and G7 outputs
are written. --write-evidence certifies G7; it never starts Stage8.
"""
import argparse
from datetime import date
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from ..check_migration import assess_readiness, load_stage_status
from ..validate_g2_readiness import assess_g2_inputs
from ..experiments.run_stage7 import evaluate
from ..model.config import load_model_config
from .stage3_independent import compute, encode
from .validate_stage3 import implementation_comparison
from .stage4_cases import run_cases
from .g5_paper_readiness import assess_paper_readiness
from .validate_stage6 import assess_training, verified_stage6
from .stage7_integrity import ROOT, WORKSPACE, PACK, sha, write, protection_review
from .stage7_freeze import verify_freeze
from .stage7_phase_envelope import phase_envelope
from .fdrs_semantics import freeze_integrity


def regression():
    environment = os.environ.copy(); environment['PYTHONUTF8']='1'
    commands = {'plain_unittest_discovery': [sys.executable,'-m','unittest','discover','-s','r20_6g_tsn/tests','-v'],
        'historical_formal_runner': [sys.executable,'-m','r20_6g_tsn.verification.stage6_regression']}
    results = {}
    for name, command in commands.items():
        process = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, encoding='utf-8')
        log = process.stdout+process.stderr
        path=PACK/(name+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(log,encoding='utf-8',newline='\n')
        match=re.search(r'Ran (\d+) tests?',log)
        results[name]={'passed':process.returncode==0,'count':int(match[1]) if match else 0,
            'returncode':process.returncode,'log':path.relative_to(WORKSPACE).as_posix(),
            'production_loader_patch_required':False}
    if importlib.util.find_spec('pytest'):
        p=subprocess.run([sys.executable,'-m','pytest','r20_6g_tsn/tests','-q'],cwd=ROOT,env=environment,
            capture_output=True,text=True,encoding='utf-8')
        log=p.stdout+p.stderr;(PACK/'pytest.txt').write_text(log,encoding='utf-8')
        results['pytest']={'executed':True,'passed':p.returncode==0,'returncode':p.returncode}
    else:
        results['pytest']={'executed':False,'reason':'pytest is not installed in this environment; ordinary stdlib discovery is the validated standard entry.'}
    return results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence',action='store_true')
    args=parser.parse_args(argv)
    before=assess_readiness()
    g2=assess_g2_inputs()
    profile=WORKSPACE/'configs/study_profile.json'
    independent=compute(profile)
    g3=implementation_comparison(independent,profile)
    g4=run_cases()
    g5=assess_paper_readiness()
    g6=assess_training()
    print('Rechecked G2/G3/G4/G5/G6 independently; running frozen shared suite.',flush=True)
    evaluation=evaluate(write_reports=True)
    write(PACK/'evaluation/review.json',evaluation)
    stability=json.loads((PACK/'training/stability_review.json').read_text(encoding='utf-8'))
    stability_hashes=True
    for seed,record in stability['results'].items():
        base=WORKSPACE/('artifacts/stage6/training' if seed in ('42','7') else 'artifacts/stage7/training')
        stability_hashes &= sha(base/('seed'+seed)/'last.pt')==record['checkpoint_sha256']
    tests=regression()
    after=assess_readiness()
    protection=protection_review();freeze=verify_freeze()
    envelope=phase_envelope(load_model_config())
    ten=freeze_integrity()['original_ten_integrity']
    criteria={
        'G1_G6_verified_before_and_after':all(before['verified_gates'][f'G{i}'] and after['verified_gates'][f'G{i}'] for i in range(1,7)) and verified_stage6(),
        'G2_inputs_standard_conditions':g2['profile_ready'],
        'G3_independent_math_and_zero_differences':independent['G3_mathematical_acceptance'] and g3['passed'],
        'G4_106_checks':g4['passed'] and len(g4['checks'])==106,
        'G5_original_44_replays_and_limitations':g5['passed'] and not g5['author_fidelity_certified'],
        'G6_frozen_training_valid':g6['passed'],
        'ordinary_discovery_and_formal_runner':all(tests[n]['passed'] and tests[n]['count']>=309 for n in ('plain_unittest_discovery','historical_formal_runner')),
        'pytest_if_available':not tests['pytest']['executed'] or tests['pytest']['passed'],
        '83_scenarios_415_replays_all_independent_bounds_and_repeat':evaluation['passed'] and evaluation['scenario_count']==83 and evaluation['policy_replays']==415,
        'shared_actual_kernel_inputs_all_methods':all(evaluation['fairness_checks'].values()),
        'PPO_reward_windows_match_actual_delivery_events':all(by['PPO_without_VQ']['checks']['reward_exact_event_windows'] for by in evaluation['checks'].values()),
        'three_initialization_seeds_finite_nonidle_and_entropy':stability['passed'] and stability_hashes and stability['seeds']==[42,7,19],
        'same_seed19_checkpoint_and_logs_byte_repeat':all(sha(PACK/'training/seed19'/p)==sha(PACK/'training/seed19_repeat'/p) for p in ('initial.pt','last.pt','logs.json','manifest.json')),
        'PPO_contract_checkpoint_suite_frozen':freeze['passed'],
        'history_snapshots_and_current_test_successors':protection['passed'],
        'original_ten_R16_sources_unchanged':len(ten)==10 and all(ten.values()),
        'phase_dependent_deadline_not_misrepresented':envelope['integer_phase_envelopes']['2']['reachable_phase_ticks']==565,
        'no_VQ_no_algorithm_ranking':not evaluation['performance_conclusions']}
    # Causal actor/critic and mask counterfactuals are executed by ordinary
    # discovery, not inferred solely from labels in this report.
    causal_tests=('test_TB_future_does_not_change_observation_mask_actor_or_critic',
        'test_future_arrival_does_not_change_observation_or_mask',
        'test_hidden_CQF_state_does_not_change_reachability_mask',
        'test_decode_result_hidden_until_feedback')
    log=(PACK/'plain_unittest_discovery.txt').read_text(encoding='utf-8')
    criteria['information_permission_counterfactuals_executed']=tests['plain_unittest_discovery']['passed'] and all(n in log for n in causal_tests)
    result={'gate':'G7','date':date.today().isoformat(),'passed':all(criteria.values()),
        'criteria':criteria,'blockers':[k for k,v in criteria.items() if not v],
        'tests':tests,'new_tests':tests['plain_unittest_discovery']['count']-278,
        'original_ten_sources_unchanged':all(ten.values()), 'PPO_algorithm_reward_state_changed':False,
        'historical_live_test_successor_exception':protection['changed_live_files'],
        'historical_protected_artifacts_exact':all(protection['historical_exact_bytes'].values()),
        'evaluation_summary':{k:v for k,v in evaluation.items() if k not in ('checks','descriptive_metrics','semantic_replay_hashes','shared_environment_fingerprints')},
        'phase_envelope':envelope,'stability_seeds':stability['seeds'],
        'G1_G6_rechecks':{'G2':g2['profile_ready'],'G3_checks':len(independent['checks']),
            'G4_checks':len(g4['checks']),'G5':g5['passed'],'G6':g6['passed']},
        'FDRS_author_fidelity_certified':False,'G5_rule':'G5-PAPER-v2',
        'stage8_conditions_satisfied':all(criteria.values()),'stage8_entered':False,
        'limitations':['Finite scenarios and three initialization seeds do not prove universal stability or 6G validity.',
            'CQF-background tests are ingress-only; no simultaneous hidden radio/background extension was introduced.',
            'Arrival phase scan does not model imperfect clock observation.',
            'Forced retry and correlated scenarios are explicit branch counterexamples, not iid draws at the stated marginal p.',
            'Nominal Wilson intervals are descriptive iid references; serial dependence and 1-1e-5 reliability are not certified.',
            'FDRS offset and PPO UL selection have distinct native action spaces, despite identical environment inputs.']}
    write(PACK/'protection_review.json',protection)
    write(PACK/'prior_gate_recheck.json',{'G3':encode(g3),'G4_passed':g4['passed'],
        'G5':{k:v for k,v in g5.items() if k!='replay_match_checks'},'G6_passed':g6['passed'],
        'phase_envelope':envelope})
    if args.write_evidence:
        paths={'configs/study_profile.json','configs/source_registry.json','configs/stage6_ppo.json',
            'configs/stage7_experiment.json','scenarios/stage7_evaluation.json',
            'artifacts/stage7/suite_precommit.json','artifacts/stage7/test_fixture_revision.json',
            'artifacts/stage7/entry/manifest.json','artifacts/stage7/baseline_freeze.json',
            'artifacts/stage7/evaluation/review.json','artifacts/stage7/training/stability_review.json',
            'artifacts/stage7/protection_review.json','artifacts/stage7/prior_gate_recheck.json',
            'docs/STAGE7_MIGRATION_VALIDATION.md','docs/STAGE7_EXECUTION_INDEX.md',
            'docs/STAGE7_MIGRATION_PROGRESS.md'}
        paths.update(p.relative_to(WORKSPACE).as_posix() for p in (WORKSPACE/'verification').glob('stage7*.py'))
        paths.update({'verification/validate_stage7.py','experiments/run_stage7.py','experiments/stage7_suite.py',
            'experiments/stage7_stability.py','tests/test_stage7_validation.py','tests/test_parameter_contract.py'})
        paths.update(p.relative_to(WORKSPACE).as_posix() for p in (PACK/'evaluation/replays').glob('*.json'))
        paths.update(p.relative_to(WORKSPACE).as_posix() for p in (PACK/'training').glob('*/*') if p.is_file())
        paths.update((PACK/(n+'.txt')).relative_to(WORKSPACE).as_posix() for n in ('plain_unittest_discovery','historical_formal_runner'))
        paths.update(p.relative_to(WORKSPACE).as_posix() for p in (PACK/'recertification').glob('*.json'))
        result['input_hashes']={p:sha(WORKSPACE/p) for p in sorted(paths)}
        freeze_record=json.loads((PACK/'baseline_freeze.json').read_text(encoding='utf-8'))
        result['root_baseline_source_hashes']=freeze_record['files']
        target=PACK/'G7_review.json';write(target,result)
        status=load_stage_status()
        status['gates']['G7'].update(status='passed' if result['passed'] else 'blocked',
            evidence_path=target.relative_to(WORKSPACE).as_posix(),evidence_sha256=sha(target))
        write(WORKSPACE/'docs/execution_20260930/stage_status.json',status)
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_hashes','root_baseline_source_hashes','phase_envelope')},ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
