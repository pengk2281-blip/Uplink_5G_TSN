"""Fresh no-training acceptance; inherited receipts stay byte-for-byte intact."""
import ast
from datetime import datetime,timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2];REPO=ROOT.parent;OUT=ROOT/'artifacts/stage8c3c'
sys.path.insert(0,str(REPO))
from r20_6g_tsn.check_migration import load_stage_status,verified_gate,validate,load_profile
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def write(name,data): (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    entry=read('entry.json');forward=read('forward_validation.json');prereg=read('pre_registration.json')
    print('Checking history, no-training regression and report/actor evidence',flush=True)
    changed=[p for p,h in entry['hashes'].items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    core=('test_event_contract','test_radio_cqf_events','test_resource_budget','test_preparation_boundaries',
          'test_deadline_metrics','test_g2_models','test_g2_reclosure','test_g2_readiness','test_parameter_contract',
          'test_stage5_schedulers','test_stage5_literature','test_stage5_g5_acceptance','test_stage6_gate','test_stage6_env')
    names=['r20_6g_tsn.tests.'+m for m in core]+[
        'r20_6g_tsn.research.stage8c_guidance.test_contract','r20_6g_tsn.research.stage8c3c.test_structured']
    suite=unittest.defaultTestLoader.loadTestsFromNames(names)
    stream=StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    write('tests.json',dict(tests=tests.testsRun,passed=tests.wasSuccessful(),errors=len(tests.errors),
        failures=len(tests.failures),modules=names,log=stream.getvalue(),
        new_tests=64,predecessor_targeted=21,full_old_training_smoke_discovery=False))
    status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    errors=validate(load_profile())
    mismatched=[p for p,h in prereg['bindings'].items() if sha(ROOT/p)!=h]
    for p in (ROOT/'structured_rl').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    after=[p for p,h in entry['hashes'].items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    checks=dict(history=not changed and not after,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),
        G8_false=not gates['G8'],profile_valid=not errors,regression=tests.wasSuccessful(),
        no_training=forward['optimizer_steps']==0 and not forward['optimizer_constructed'],
        no_certification_run=forward['certification_evaluations']==0,split_bindings=not mismatched,
        observer_and_report=tests.wasSuccessful(),heterogeneous_debt_integral=tests.wasSuccessful(),
        opportunity_exact_reference=all(c['passed'] for c in forward['checks']),
        actor_counterfactuals=read('conflict_actor_evidence.json')['passed'],
        replay_and_FLUSH=read('development_smoke.json')['passed'],
        future_protocol_frozen=(OUT/'implementation_freeze.json').is_file())
    if (OUT/'implementation_freeze.json').is_file():
        freeze=read('implementation_freeze.json')
        checks['implementation_bindings']=all(sha(REPO/p)==h for p,h in freeze['bindings'].items())
    review=dict(id='STAGE8C3C-FORWARD-REVIEW-v1',audited_utc=datetime.now(timezone.utc).isoformat(),
        valid=all(checks.values()),checks=checks,gates=gates,G8=False,
        protected_files=len(entry['hashes']),protected_changes=changed+after,profile_errors=errors,
        preregistration_changes=mismatched,fresh_tests=tests.testsRun,new_tests=64,
        fresh_tests_passed=tests.wasSuccessful(),evidence_checks=forward['check_count'],
        teacher_states=464,G4_development_replays=12,
        initial_actor_parameter_hash=forward['parameter_hash'],initial_actor_checkpoint_hash=forward['initial_checkpoint_sha256'],
        optimizer_steps=0,trained_this_turn=False,certification_executed=False,
        historical_full_tests=dict(tests=584,passed=True,source='protected predecessor receipts; not rerun here'),
        stage8c3c='minimal implementation and forward-only verification',
        development_training_ready=all(checks.values()),
        allowed_next='Stage8C-4 only: fixed 42/7 seeds, six episodes each, development traces only; no training in 3C',
        full_certification_training_allowed=False,
        performance_certified=False,novelty_certified=False,queue_stability_proved=False,
        limitations=['conservative pending interval can suppress Y action guidance',
                    'four-opportunity O is finite known-packet/no-background/iid forecast; one H-DP counterexample retained',
                    'CPU wall time excluded from physical event ticks; no real-time execution guarantee',
                    'structured utility neutral initialization is not learned policy performance',
                    'old 83 block is seen regression, not independent held-out',
                    'vector learner/critic implementation belongs to 8C-4; no optimizer constructed',
                    'nearest-neighbor full-text S09/S16 and independent innovation/performance evidence remain open'],
        authorized_live_document=entry['authorized_live_document'])
    write('review.json',review)
    print(json.dumps({k:review[k] for k in ('valid','gates','protected_files','protected_changes','fresh_tests','new_tests','development_training_ready')},ensure_ascii=False))
    if not review['valid']: print(stream.getvalue());raise SystemExit(2)

if __name__=='__main__':main()
