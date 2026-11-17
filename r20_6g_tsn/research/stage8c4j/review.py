from datetime import datetime,timezone
from fractions import Fraction as F
from .common import *
from ...check_migration import verified_gate,load_stage_status,validate,load_profile

def main():
    entry=read(OUT/'entry.json');changed=changes();status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    a=read(OUT/'analysis.json');r=read(OUT/'rule_analysis.json');tests=read(OUT/'tests.json')
    census=read(OUT/'freedom_summary.json');f=read(OUT/'feasibility.json');p=read(OUT/'paired_summary.json')
    grid=read(OUT/'grid_manifest.json')
    semantic=read(OUT/'fnt_definition_review.json')
    checks=dict(protected_history=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],
        profile_valid=not validate(load_profile()),fresh_nontraining_tests=tests['passed'],
        protocol_unchanged=sha(ROOT/'docs/STAGE8C4J_PROTOCOL.md')==entry['protocol_sha'],
        grid_unchanged=sha(OUT/'grid.json')==grid['grid_sha'],grid_size=len(f['rows'])==51,
        all_regions_have_certificates=all(v['region'] in ('F','B','I') and
            (any(x['excludes'] for x in v['outer']) if v['region']=='I' else v['inner'] is not None) for v in f['rows']),
        no_false_I_from_heuristic=all(F(v['Gamma_U'])<0 for v in f['rows'] if v['region']=='I'),
        causal_inner_service_exact=all(F(v['Gamma_L'])>=0 for v in f['rows'] if v['region'] in ('F','B')),
        all_main_rule_replays=r['rule_replays']==275,all_simple_rules=len(read(OUT/'simple_summary.json'))==48,
        fair_exogenous_hashes=r['fairness_hashes'],all_51_structural_census=len(census['rows'])==51,
        census_G4_actions_metrics_exact=all(v['endpoint_and_G4_exact'] for v in census['rows']),
        all_sample_all_actions_three_tapes=p['roots']==131 and p['suffix_runs']==822 and p['CRN']==[0,1,2],
        baseline_business_restored=a['original_endpoint_verified']==131,
        broad_ELR_scope_explicit=all(v['exact_population_ELR'] is None and v['vector_nondominant_candidates'] is not None for v in a['regional'].values()),
        no_scope_overclaim=all(F(v['ELR_unlabelled_upper'])>=F(v['ELR_tied_subset_upper']) for v in a['regional'].values()),
        strict_FNT_has_SLA_counterexample=semantic['strict_SLA_FNT_points']==7 and all(v['no_future_truth'] for v in semantic['finite_exposure_proofs']),
        no_V3=not a['V3_allowed'],no_8C5=not a['Stage8C5_allowed'],
        no_policy_training=entry['policy_updates']==a['policy_updates']==p['policy_updates']==0,
        no_held_out_access=not entry['certification_access'] and not a['held_out_access'] and not p['certification_access'])
    result=dict(id='STAGE8C4J-OPERATING-REGION-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,gates=gates,G8=False,
        protected_files=len(entry['hashes']),protected_changes=changed,
        F=f['counts']['F'],B=f['counts']['B'],I=f['counts']['I'],FNT_configs=r['FNT_configs'],ALW_confirmed=a['ALW_count'],
        strict_SLA_FNT=semantic['strict_SLA_FNT_points'],strict_FNT_ALW_confirmed=0,
        full_ALW_population_unknown=True,broad_structural_frame_known=True,tied_G_sample_scope_only=True,
        Learning_Region='not certified; not disproved',Stage8C5_allowed=False,V3_created=False,
        policy_updates=0,formal_policy_checkpoints=0,training_seeds_added=0,training_episodes_added=0,
        certification_semantic_access=False,tests_fresh=tests['tests'],new_tests=tests['new_tests'],
        test_inventory=tests['total_inventory'],full_inventory_fresh_executed=False,
        test_modules_isolated=tests['isolated_modules'],RL_admissibility=a['admissibility'])
    docs=['STAGE8C4J_PROTOCOL.md','SLA_FEASIBILITY_REGION_MAP.md','FEASIBLE_NONTRIVIAL_REGION_ANALYSIS.md',
        'ACTIONABLE_LEARNING_WINDOWS.md','STRUCTURED_POLICY_GAP_IN_FNT.md','RL_PROBLEM_ADMISSIBILITY_REVIEW.md',
        'STAGE8C4J_RESULTS.md','STAGE8C4J_EXECUTION_INDEX.md']
    bindings={p.relative_to(REPO).as_posix():sha(p) for p in (ROOT/'research/stage8c4j').glob('*.py')}
    bindings.update({(ROOT/'docs'/d).relative_to(REPO).as_posix():sha(ROOT/'docs'/d) for d in docs})
    solver=REPO/'rl_training/stage8c4j_capacity.py';bindings[solver.relative_to(REPO).as_posix()]=sha(solver)
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,protected_entry_sha=sha(OUT/'entry.json')))
    write('review.json',result)
    print('4J evidence complete',result['evidence_complete'],'history changes',len(changed),'fresh tests',tests['tests'],
        'Gates',gates,'RL not certified; G8=false',flush=True)
    if not result['evidence_complete']:
        print({k:v for k,v in checks.items() if not v});raise SystemExit(2)

if __name__=='__main__':main()
