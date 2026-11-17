"""Seal read-only observations and register, without running new controls."""
from .audit import BASE,ROOT,OLD,SOURCE,OUT,read,sha,save,F
from pathlib import Path
from time import monotonic

REPORT=BASE/'docs/G8_RL_BOUNDARY_READONLY_ANALYSIS_20261016.md'
PROTO=BASE/'docs/G8_RL_BOUNDARY_ISOLATION_V1_PROTOCOL.md'


def check_support_structure(saved):
    """Independent metadata comparison only; no value targets or policies built."""
    full={}
    for k in (1,2):
        source=read(SOURCE/'full'/f'graph{k}_lexicographic.json')
        full[k]=({r['node']:{a:tuple(map(F,q)) for a,q in r['actions']} for r in source['Q_rows']},
                 {int(n):a for n,a in source['policy'].items()})
    for r in saved:
        k=r['plan'];seed=r['seed'];fq,fp=full[k]
        table=read(OLD/'tables'/f'g{k}_s{seed}_B_M.json')
        counts={row['node']:{a:c for a,q,c in row['actions']} for row in table['rows']}
        visited=[n for n,aa in counts.items() if any(aa.values())]
        missing=[n for n in visited if not any(c and fq[n][a]==fq[n][fp[n]] for a,c in counts[n].items())]
        assert r['visited_states']==len(visited)
        assert r['visited_states_without_frozen_optimal_vector_in_support']==missing
        assert r['visited_competitive_rows']==sum(c>0 for n,aa in counts.items() if len(aa)>1 for c in aa.values())
        e=read(OLD/'evaluations'/f'g{k}_s{seed}_B_M.json')['evaluation']
        partial=F(0);whole=F(0)
        for x in e['visited_support_violating_states']:
            n=x['node']
            if len(counts[n])<=1:continue
            if any(counts[n].values()):partial+=F(x['occupancy'])
            else:whole+=F(x['occupancy'])
        assert (partial,whole)==(F(r['unknown_competitive_partial_state_decisions']),F(r['unknown_competitive_whole_state_decisions']))


def main():
    started=monotonic();parent=OLD/'closure_manifest.json';receipt=OLD/'readonly_closure_receipt.json'
    assert read(receipt)['passed'] and read(receipt)['closure_manifest_sha256']==sha(parent)
    bindings=dict(read(parent)['bindings'])
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    assert len(bindings)==7478 and read(OUT/'input_audit.json')['passed']
    obs=read(OUT/'observations.json');structure=read(OUT/'support_structure.json')
    check_support_structure(structure)
    assert len(obs)==len(structure)==6
    assert sum(r['visited_rows'] for r in obs)==1174
    assert sum(r['distinct_boundary_states'] for r in obs)==468
    assert sum(r['static_edge_records_read'] for r in obs)==1883
    assert sum(len(r['unknown_competitive_rows']) for r in obs)==2778
    assert sum(r['visited_competitive_rows'] for r in structure)==174
    assert [len(r['visited_states_without_frozen_optimal_vector_in_support']) for r in structure]==[0,0,0,10,9,7]
    assert [r['competitive_boundary_states'] for r in obs]==[0,0,0,27,26,32]
    assert all(d['competitive_unknown_decisions']=='0' for r in obs if r['plan']==1 for d in r['deployments'])
    allocated=dict(graph_layout=2,K_build_and_independent=12,K_evaluate=12,
        C_assignment_and_independent=6,C_evaluate=6,F_targets_and_independent=12,F_evaluate=12,
        S_assignment_and_independent=12,S_evaluate=12)
    assert sum(allocated.values())==86
    save(OUT/'protocol_registration.json',dict(status='REGISTERED_NOT_EXECUTED',
        protocol=PROTO.relative_to(ROOT).as_posix(),protocol_sha256=sha(PROTO),
        report=REPORT.relative_to(ROOT).as_posix(),report_sha256=sha(REPORT),
        primary_hypothesis='H_B: boundary-only correction suffices in all six frozen cells',
        controls=['K_boundary_only','C_deployment_only_positive_graph','F_empirical_fixed_optimal_continuation','S_exact_sides_fixed_F_time'],
        seeds=[42,43,44],plans=[1,2],new_K_tables=6,new_C_tables=3,new_F_tables=6,new_S_tables=6,
        new_policy_evaluations_max=21,new_row_backups_max=2348,new_independent_backups_max=2348,
        controlled_vector_assignments_max=5730,independent_vector_assignment_checks_max=5730,
        K_boundary_cache_vectors=468,independent_boundary_checks=468,
        existing_model_edge_records_K=1883,existing_observations_F=9216,
        scan_allocation=allocated,scans_planned=86,scans_max=96,
        closure_reserve_seconds=590,wall_seconds_max=600,
        new_paths_max=0,new_real_tasks_max=0,new_real_training_max=0,new_full_optimal_or_LP_solves_max=0,
        side_constraints='exact <=0',positive_gap_max='min(1/1000, headroom/10) pp',
        zero_K_Q_and_policy_identity_required=True,oracle_information_diagnostic_only=True,
        no_best_variant_selection=True,no_automatic_real_training_admission=True,
        old_stops_preserved=True,old_real_task_starts=578,G8_original=False))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    for p in (parent,receipt,REPORT,PROTO,*Path(__file__).parent.glob('*.py'),*OUT.glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save(OUT/'delivery_manifest.json',dict(bindings=bindings,parent_manifest_sha256=sha(parent),
        readonly_analysis=True,future_controls_not_executed=True,historical_inputs_unchanged=True))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    save(OUT/'final_receipt.json',dict(passed=True,registered_not_executed=True,
        verified_bindings=len(bindings),manifest_sha256=sha(OUT/'delivery_manifest.json'),
        new_Q_updates=0,new_value_propagations=0,new_policy_evaluations=0,
        new_paths=0,new_real_tasks=0,new_real_training=0,old_real_task_starts=578,
        readonly_register_seconds=monotonic()-started))
    print(dict(passed=True,registered_not_executed=True,verified_bindings=len(bindings),
        new_Q_updates=0,new_value_propagations=0,new_policy_evaluations=0),flush=True)


if __name__=='__main__':main()
