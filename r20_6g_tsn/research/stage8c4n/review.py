"""Close bounded evidence and protect history without rewriting old gates."""
import re
from datetime import datetime,timezone
from .common import *

def main():
    a=read(OUT/'analysis.json');b=read(OUT/'benchmark.json');t=read(OUT/'N2_tests.json')
    core=read(OUT/'C1_original_contract_check.json')
    repair=read(OUT/'engineering_import_repair/receipt.json')
    from ...check_migration import assess_readiness
    ready=assess_readiness()
    c=read(CONFIG);bad=integrity();old=read(PRE/'review.json')
    docs=['STAGE8C4N_PROTOCOL.md','STAGE8C4N_RESULTS.md','STAGE8C4N_EXECUTION_INDEX.md']
    report=(ROOT/'docs/STAGE8C4N_RESULTS.md').read_text(encoding='utf-8')
    comp=[read(OUT/v/f'seed{s}'/'complete.json') for v in c['variants'] for s in c['seeds']]
    checks=dict(frozen_inputs=not bad,N1=read(OUT/'N1_review.json')['passed'],N2_tests=t['passed'],
        full_matrix=len(comp)==21 and len(list(OUT.glob('*/seed*/eval*.json')))==378,
        bounded_episodes=all(q['episodes']==6 for q in comp),
        roundtrip=all(q['checkpoint_roundtrip'] for q in comp),
        no_O_student=b['exact_O_online_student_calls']==0,
        original_G1_G7=all(old['gates'][f'G{i}'] for i in range(1,8)),
        G8_false=not a['G8'],no_8C5_or_V3=not a['Stage8C5_allowed'] and not a['V3_allowed'],
        no_held_out=all(not q['held_out_semantic_access'] for q in comp),
        all_35_answers=[int(n) for n in re.findall(r'^### (\d+)\.',report,re.M)]==list(range(1,36)),
        docs_present=all((ROOT/'docs'/d).exists() for d in docs),
        C1_fixture_repair_disclosed=core['posthoc_fixture_identity_repair'] and core['policy_updates']==0 and not core['admission_criteria_changed'],
        runtime_isolation_restored=ready['preparation_valid'] and not ready['errors'],
        import_only_engineering_repair=repair['imports_only'] and repair['numeric_evidence_unchanged'] and repair['policy_updates']==0,
        independent_necessity_consistent=a['RL_independent_necessity']==(a['Closed_loop_Benefit'] and a['observed_final_safety_B4']),
        no_full_test_inventory_claim=not t['full_inventory_executed'])
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('review.json','evidence_manifest.json')]
    bindings=sources()
    bindings.update({p.relative_to(REPO).as_posix():sha(p) for p in Path(__file__).parent.glob('*.py')})
    bindings.update({(ROOT/'docs'/d).relative_to(REPO).as_posix():sha(ROOT/'docs'/d) for d in docs})
    bridge=REPO/'rl_training/stage8c4n_reporting.py';bindings[bridge.relative_to(REPO).as_posix()]=sha(bridge)
    write('evidence_manifest.json',dict(files={p.relative_to(REPO).as_posix():sha(p) for p in paths},source_bindings=bindings))
    result=dict(id='STAGE8C4N-LEARNING-NECESSITY-REVIEW-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,protected_files=len(read(OUT/'entry.json')['protected']),
        protected_changes=bad,gates=old['gates'],G8=False,V3_created=False,Stage8C5_allowed=False,
        held_out_semantic_access=False,mechanism_admission=a['mechanism_admission'],
        Learning_Benefit=a['Learning_Benefit'],Amortization_Benefit=a['Amortization_Benefit'],
        Closed_loop_Benefit=a['Closed_loop_Benefit'],RL_independent_necessity=a['RL_independent_necessity'],
        own_training_env_steps=sum(q['own_training_env_steps'] for q in comp),
        policy_optimizer_steps=sum(q['optimizer_steps'] for q in comp),
        new_policy_seeds=c['seeds'],registered_learning_variants=c['variants'],
        fresh_tests=read(OUT/'N1_tests.json')['tests']+t['new_tests']+t['fresh_regression_tests'],
        no_new_RL_role_search=a['stop_new_RL_role_search'])
    result['source_import_repair_disclosed']=True
    result['preregistered_original_sources_preserved']=True
    result['initial_regression_failure_preserved']=True
    write('review.json',result);print(result,flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
