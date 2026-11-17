from datetime import datetime,timezone
from r20_6g_tsn.check_migration import verified_gate,load_stage_status,validate,load_profile
from .common import *

def main():
    entry=read(OUT/'entry.json');changed=changes();status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    comp=read(OUT/'comparison.json');audit=read(OUT/'audit.json');graph=read(OUT/'structure_audit.json');timing=read(OUT/'timing_calendar_optimized.json');mech=read(OUT/'model_integrity.json');hybrid=read(OUT/'hybrid_audit.json');tests=read(OUT/'tests.json');clock=read(OUT/'complexity.json')
    gates_o={}
    for r in comp['results']:
        checks={}
        for corpus,v in r['corpora'].items():
            checks[corpus]=dict(nontrivial=v['strata']['nontrivial']['top1'] is not None and v['strata']['nontrivial']['top1']>=.9,
                opportunity_sensitive=v['strata']['opportunity_sensitive']['top1'] is not None and v['strata']['opportunity_sensitive']['top1']>=.9,
                pairwise=v['pairwise_accuracy'] is not None and v['pairwise_accuracy']>=.9,
                high_regret_error=v['strata']['high_regret']['selected_high_regret_error'] is not None and v['strata']['high_regret']['selected_high_regret_error']<=.01)
        a=next(x for x in audit['models'] if x['target']==r['target']);tm=next(x for x in timing['results'] if x['target']==r['target']);m=next(x for x in mech if x['target']==r['target'])
        checks.update(core_raw=a['core_correct']==a['core_total'],cross_flow_sign=a['externality']['sign_accuracy'] is not None and a['externality']['sign_accuracy']>=.9,
            cross_flow_recall=a['externality']['detection_recall'] is not None and a['externality']['detection_recall']>=.9,
            hybrid_efficiency=tm['hybrid_saving_vs_optimized']>=.2,permutation=m['permutation'],VQ_O_separation=m['O_debt_invariant'])
        gates_o[r['target']]=checks
    co1=any(all(all(v.values()) if isinstance(v,dict) else v for v in ch.values()) for ch in gates_o.values())
    scaling=read(OUT/'scaling_calendar_optimized.json')['rows']
    co2=graph['Fraction_coordinate_identity'] and all(r['speedup']>1 for r in scaling) and clock['calendar_repair_equal_states']==727
    review_checks=dict(history=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],
        profile_valid=not validate(load_profile()),tests=tests['passed'],protocol_unchanged=sha(ROOT/'docs/STAGE8C4G_PROTOCOL.md')==entry['protocol_sha'],
        dataset_unchanged_after_fit=sha(OUT/'dataset.json')==read(OUT/'supervised_entry.json')['dataset_sha'],
        exact_coordinates=graph['Fraction_coordinate_identity'],bounds=graph['bounds_violations']==0,
        save_load=all(m['save_load_equal'] for m in mech),permutation=all(m['permutation'] for m in mech),
        no_policy_updates=comp['policy_updates']==0,
        exact_calendars_and_inputs_equal=clock['calendar_repair_equal_states']==clock['causal_input_equal_states']==727,
        same_information_grouping=all(f['geometry_overlap']==0 and not(set(f['train_groups'])&set(f['valid_groups'])) for r in comp['results'] for f in r['fits']))
    result=dict(id='STAGE8C4G-STRUCTURE-EXACT-v1',utc=datetime.now(timezone.utc).isoformat(),evidence_complete=all(review_checks.values()),checks=review_checks,
        gates=gates,G8=False,protected_files=len(entry['hashes']),protected_changes=changed,C_O1='Go' if co1 else 'No-Go',
        outcome='C-O1' if co1 else 'C-O2' if co2 else 'C-O3',C_O_gate=gates_o,
        official_policy_training_allowed=False,V2_generation_allowed=False,V2_generated=False,certification_semantic_access=False,
        supervised_CV_fits=22,supervised_final_diagnostic_fits=2,supervised_steps_per_fit=240,nonlinear_refits=0,
        policy_updates=0,additional_policy_episodes=0,additional_policy_seeds=0,
        tests_fresh=tests['tests'],new_tests=tests['new_tests'],test_inventory=tests['total_inventory'],full_inventory_fresh_executed=False,
        limitations=['Conservative graph has many false positives; no missing edges in 727 states is not a universal graph accuracy certification',
            'Only ten nonzero intervention coordinates; no broad cross-domain generalization claim',
            'Full/residual model raw C1 core fails; exact fallback 100% cannot certify raw approximator',
            'Development O-sensitive denominator zero is unavailable, not pass',
            'Mathematical coordinate intervals are valid but loose; empirical calibration is not a deployment guarantee',
            'Residual lower coordinate MAE does not imply easier decision learning',
            'CPU profile/memory probes are not real-time RAN deployment evidence',
            'Lossless acceleration leaves exponential branch growth intact',
            'C-O2 alone does not reopen policy training or V2 generation; future exact-interface decision must be explicit',
            'Frozen generic public feature builder still materializes its calendar before applying an override; hybrid timing honestly includes this cost',
            'Legacy STAGE8C_EXECUTION_INDEX hash stays fixed; successor index is an explicit addendum'])
    docs=['STAGE8C4G_PROTOCOL.md','STAGE8C4G_EXECUTION_INDEX.md','OPPORTUNITY_EXACT_COMPLEXITY_PROFILE.md','OPPORTUNITY_ANALYTIC_BOUNDARY_CATALOG.md','OPPORTUNITY_INTERACTION_GRAPH.md','STRUCTURE_PRESERVING_O_APPROXIMATION.md','OPPORTUNITY_APPROXIMATION_SAFETY_BOUNDS.md']
    bindings={p.relative_to(REPO).as_posix():sha(p) for p in (ROOT/'research/stage8c4g').glob('*.py')}
    bindings.update({(ROOT/'docs'/name).relative_to(REPO).as_posix():sha(ROOT/'docs'/name) for name in docs})
    p=REPO/'rl_training/stage8c4g_residual.py';bindings[p.relative_to(REPO).as_posix()]=sha(p)
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,protected_entry_sha=sha(OUT/'entry.json')))
    write('review.json',result)
    print('4G complete',result['evidence_complete'],'outcome',result['outcome'],'G8=false','protected changes',len(changed),'tests',tests['tests'],flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
