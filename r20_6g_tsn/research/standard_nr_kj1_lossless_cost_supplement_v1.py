"""Target only new, decision-preserving reductions within the original budget."""
import json
import hashlib
import time
import tracemalloc
from pathlib import Path
from r20_6g_tsn.research import standard_nr_kj1_controllers_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
from r20_6g_tsn.research import standard_nr_kj1_optimized_v1 as O
from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import FOLDER,public_cost_root,sha,ROOT


def run():
    output=FOLDER/'lossless_optimization.json'
    if output.exists() or (FOLDER/'optimization_launch.json').exists():raise RuntimeError('supplement already attempted')
    first=json.loads((FOLDER/'results.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in first['input_sha256'].items())
    previous=first['aggregate_timed_compute_seconds'];remaining=60-previous
    spent=sum(r['statistics'].get('expanded_transitions',0) for r in first['controller_costs'])
    fresh=sum(r['public_model_fresh_computations'] for r in first['controller_costs'])
    (FOLDER/'optimization_launch.json').write_text(json.dumps({
        'kind':'same-root targeted lossless implementation supplement, not new scientific attempt',
        'remaining_timed_compute_seconds':remaining,'total_envelope_seconds':60,
        'remaining_actor_transition_budget':100000-spent,'remaining_model_computation_budget':100000-fresh,
        'root_unchanged':True,'horizon_unchanged':61440,'root_menu_not_truncated':True,
        'optimized_source_sha256':sha(Path(O.__file__)),'supplement_source_sha256':sha(Path(__file__)),
        'parent_result_sha256':sha(FOLDER/'results.json'),'business_comparisons':0},indent=2)+'\n',encoding='utf-8')
    start=time.perf_counter();tracemalloc.start();rows=[]
    tick,records,history=public_cost_root();state=M.snapshot_from_public(tick,records,history);end=tick+61440
    base=M.Kj1PublicModel();fast=O.OptimizedPublicModel()
    assert base.actions(state,end)==fast.actions(state,end)
    selected=next(a for a in base.actions(state,end) if a.kind=='full' and a.ue_ids==(0,))
    occupied=base.branches(state,selected,end)[0].next_state
    assert base.actions(occupied,end)==fast.actions(occupied,end)
    equality_seconds=time.perf_counter()-start
    old_actions={x['controller']:x['first_action_id'] for x in first['controller_costs']}
    for name,cls in O.CONTROLLERS.items():
        left=60-previous-(time.perf_counter()-start)-0.25
        if left<=0:break
        O.OptimizedPublicModel.actions.cache_clear();M.Kj1PublicModel.branches.cache_clear();M._public_grants.cache_clear()
        model=O.OptimizedPublicModel();model.max_branch_computations=max(1,100000-fresh)
        t=time.perf_counter();snapshot=M.snapshot_from_public(tick,records,history)
        decision=cls().select(model,snapshot,budget=A.SearchBudget(
            max_transitions=max(1,100000-spent),wall_seconds=left,
            extra_memory_bytes=max(1,112*1024*1024-tracemalloc.get_traced_memory()[0])))
        seconds=time.perf_counter()-t;spent+=decision.statistics.get('expanded_transitions',0);fresh+=model.fresh_branch_computations
        ident=decision.action.action_id if decision.action else None
        if name in ('R-H','R-E') and decision.complete:assert ident==old_actions[name]
        rows.append({'controller':name,'complete':decision.complete,'status':decision.status,
                     'whole_snapshot_to_decision_seconds_instrumented':seconds,'first_action_id':ident,
                     'first_action_matches_original':ident==old_actions[name],
                     'statistics':decision.statistics,'public_model_fresh_computations':model.fresh_branch_computations,
                     'within_registered_positive_slack':decision.complete and seconds<=1096/(30720*1000),
                     'classification':'quality_reference_or_incomplete_only' if seconds>1096/(30720*1000) or not decision.complete else 'deployable_on_measured_path'})
    seconds=time.perf_counter()-start;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    assert previous+seconds<=60
    assert max(first['extra_traced_peak_bytes'],peak)<=128*1024*1024
    assert all(sha(ROOT/p)==h for p,h in first['input_sha256'].items())
    result={'id':'STANDARD_NR_KJ1_LOSSLESS_COST_SUPPLEMENT_V1_20261028',
            'decision':'LOSSLESS_MENU_AND_RULE_REDUCTION_VERIFIED__COST_RECLASSIFIED__NO_BUSINESS',
            'root_and_occupied_state_menus_exactly_equal':True,'menu_equality_check_seconds':equality_seconds,
            'root_menu_size':len(base.actions(state,end)),'controller_costs':rows,
            'supplement_seconds':seconds,'aggregate_timed_compute_seconds':previous+seconds,
            'aggregate_actor_expanded_transitions':spent,'aggregate_model_fresh_computations':fresh,
            'extra_traced_peak_bytes':peak,'original_inputs_unchanged':True,
            'root_or_parameter_sweeps':False,'formal_business_comparisons':0,'training_updates':0,
            'all_primary_realtime':len(rows)==3 and all(x['within_registered_positive_slack'] for x in rows),
            'P2_fully_evaluated':any(x['controller']=='P2' and x['complete'] for x in rows)}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'decision':result['decision'],'aggregate_seconds':previous+seconds,
                      'rows':[(x['controller'],x['complete']) for x in rows]}))


if __name__=='__main__':run()
