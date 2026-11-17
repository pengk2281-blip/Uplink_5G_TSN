"""Successor Stage8C3A/B review, protected gate checks, targeted tests only."""
import ast
from datetime import datetime,timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2];REPO=ROOT.parent;OUT=ROOT/'artifacts/stage8c_guidance'
sys.path.insert(0,str(REPO))
from r20_6g_tsn.check_migration import load_stage_status,verified_gate,validate,load_profile
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(n):return json.loads((OUT/n).read_text(encoding='utf-8'))

def main():
    entry=load('entry.json');contract=load('mixed_contract.json');ce=load('contract_evidence.json')
    oe=load('opportunity_evidence.json');ve=load('conflict_evidence.json');ke=load('kernel_evidence.json');repeat=load('repeatability.json')
    print('Checking protected historical files and gates; no training discovery',flush=True)
    changed=[p for p,h in entry['hashes'].items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    errors=validate(load_profile())
    stream=StringIO();suite=unittest.defaultTestLoader.discover(str(ROOT/'research/stage8c_guidance'),pattern='test_contract.py')
    tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    test=dict(tests=tests.testsRun,passed=tests.wasSuccessful(),errors=len(tests.errors),failures=len(tests.failures),
        scope='only research/stage8c_guidance/test_contract.py; no RL training smoke discovery',log=stream.getvalue())
    (OUT/'tests.json').write_text(json.dumps(test,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for p in (ROOT/'research/stage8c_guidance').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    src_types={'standard_explicit','standard_derived','literature_value','legacy_reused','research_assumption','unknown'}
    checks=dict(historical_protection=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],profile_valid=not errors,
        contracts_valid=all(c['passed'] for c in ce['checks']),opportunity_valid=all(c['passed'] for c in oe['checks']),
        conflicts_valid=all(c['passed'] for c in ve['checks']),unchanged_G4_crosscheck=all(c['passed'] for c in ke['checks']),
        source_types=all(v['source_type'] in src_types for cl in ('Class_A','Class_B') for v in contract[cl].values() if isinstance(v,dict) and 'source_type' in v),
        constructive_feasibility=contract['physical_witness']['achievable_upper']<contract['physical_witness']['study_eta'],
        no_oracle_feature=oe['teacher_used_to_generate_O'] is False and ke['controller_has_future_outcome_access'] is False,
        no_training=all(x['training'] is False for x in (ce,oe,ve,ke,repeat)),targeted_tests=tests.wasSuccessful(),repeatability=repeat['passed'],
        algorithm_baseline_unchanged=contract['formal_profile_changed'] is False,
        title_fixed=contract['fixed_title']=='面向6G-TSN混合流的虚拟队列引导强化学习调度研究')
    docs=[ROOT/'docs'/name for name in ('STAGE8C3_MIXED_FLOW_VQ_CONTRACT.md','STAGE8C3_OPPORTUNITY_GUIDANCE.md','STAGE8C3_RL_DESIGN.md','STAGE8C_EXECUTION_INDEX.md')]
    inputs={p.relative_to(REPO).as_posix():sha(p) for p in sorted(set(list(OUT.rglob('*'))+list((ROOT/'research/stage8c_guidance').glob('*.py'))+docs))
            if p.is_file() and p.name!='review.json' and '__pycache__' not in str(p)}
    old=json.loads((ROOT/'artifacts/stage8c_contract/review.json').read_text(encoding='utf-8'))
    rec=dict(id='STAGE8C3-GUIDANCE-REVIEW-v1',audited_utc=datetime.now(timezone.utc).isoformat(),valid=all(checks.values()),checks=checks,
        gates=gates,protected_files=len(entry['hashes']),protection_changes=changed,profile_errors=errors,
        authorized_live_doc_updates=entry['authorized_live_doc_updates'],fixed_title=contract['fixed_title'],
        fresh_evidence_checks=ce['check_count']+oe['check_count']+ve['check_count']+ke['check_count'],
        fresh_targeted_tests=tests.testsRun,fresh_targeted_tests_passed=tests.wasSuccessful(),
        bounded_states=oe['state_count'],G4_replays=ce['witness_replays']+ke['deterministic_replays'],
        historical_full_test_evidence=old['historical_test_evidence'],full_test_discovery_rerun=False,
        no_full_test_reason='Full old discovery includes RL-training smoke tests; current turn forbids training.',
        no_training=True,no_heldout=True,new_neural_network_implemented=False,
        stage8c3A='local mathematical/reported-state contract completed; deployment report assumptions explicit',
        stage8c3B='bounded fixed-policy O approximation supported; residual counterexample retained',
        stage8c3C='structured design only; pending-report belief and learner implementation not complete',
        allowed_next='minimal 3C observer/structured-network implementation and no-training tests',
        formal_RL_training_allowed=False,novelty_certified=False,performance_certified=False,queue_stability_proved=False,
        remaining=['general pending-report belief or conservative interface implementation',
                   'structured actor/vector learner and credit contract tests',
                   'freeze development/certification protocol and architecture hashes',
                   'nearest-neighbor full-text novelty review remains unresolved for S09/S16'],
        G8=False,input_hashes=inputs)
    (OUT/'review.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:rec[k] for k in ('valid','gates','protected_files','protection_changes','fresh_evidence_checks','fresh_targeted_tests','bounded_states','G4_replays','allowed_next')},ensure_ascii=False))
    if not rec['valid']:raise SystemExit(2)

if __name__=='__main__':main()
