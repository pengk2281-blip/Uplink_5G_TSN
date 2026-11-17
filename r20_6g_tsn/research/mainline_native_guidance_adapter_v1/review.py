"""Re-run the independent graph and independently audit the actual native context."""
import inspect
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .constructor import NativeConstructor
from ..mainline_binding_guard_repair_v1_1 import review as binding_review
from ..mainline_constraint_representation_adapter_v1 import review as graph_review
from ..mainline_behavior_repair_trial_v1 import review as scalar_review
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell
from ..mainline_constraint_representation_adapter_v1.fixtures import make

def main():
    cfg=read(PLAN);entry=read(PREP/'entry.json');p=read(PREP/'repair_primary_manifest.json');verify(p['bindings'],p['external'])
    begin=monotonic();end=begin+cfg['independent_review_seconds']
    with patch.object(binding_review,'PLAN',PLAN),patch.object(binding_review,'PREP',PREP),patch.object(binding_review,'RUN',RUN):binding_review.main()
    f=cfg['native_fixture'];out=PREP/'native_context';cell='B5_seed42_cp0';names=[]
    s=read(PREP/'native_supervision.json');assert s['exit_code']==0 and s['stop_reason'] is None
    r=read(out/'cells'/f'{cell}.json');k=read(out/'native'/f'{cell}.json');b=read(out/'binding'/f'{cell}.json')
    setup=read(out/'setup'/f'{cell}.json');plan=read(out/'representation'/f'{cell}.json')
    assert r['synthetic_only'] and r['no_controlled_proxy_values'] and r['certificate_scope']=='four synthetic states only'
    assert r['original_live_hash_before']==r['original_live_hash_after'] and r['blocked_live_actions']==['publish','update','step','save']
    names.extend(['actual_native_context_origin_and_scope','full_live_snapshot_equal_and_four_live_actions_blocked'])
    assert k['compiled_calls']>0 and k['compiled_calls']==r['native_calls'] and k['variant']=='batched' and k['pointer_arity']==36
    assert plan['native_backend']==setup['native_backend'] and k['library_sha256']==setup['native_backend']['library_sha256']
    names.append('actual_compiled_backend_identity_and_counts')
    assert b['normal_return'] and b['checks']['legacy']>=4 and b['checks']['binary']>0
    names.append('original_complete_binding_lifecycle_after_native_return')
    audit=audit_cell(out,cell,True);assert audit['normal_return']
    totals=audit['event_review']['completed'];assert totals['slsqp_backend']['calls']==k['compiled_calls']
    names.append('all_actual_native_events_independently_reconstructed')
    l,batch,meta,theta,delta,old,loss=make(f['variant'],f['head'],read(ROOT/cfg['learning_config']),f['states'])
    rows,ids,relations=graph_review.own_map(meta,old)
    assert rows==plan['original_rows'] and ids==plan['retained_row_ids'] and relations==plan['relations']
    names.append('actual_native_fixture_full_row_map_independent')
    with np.load(out/'fixture.npz',allow_pickle=False) as archive:a={key:archive[key] for key in archive.files}
    assert np.array_equal(a['theta'],theta.numpy()) and np.array_equal(a['delta'],delta.numpy()) and np.array_equal(a['old'],old)
    names.append('actual_native_fixture_baseline_and_original_direction_bound')
    screen=r['representation_screen'];assert screen==read(out/'screen'/f'{cell}.json')
    if screen['raw_solver']['success']:
        from ..mainline_constraint_representation_trial_v1.proxy_review import full_proxy,verify_screen
        with np.load(out/'screen'/f'{cell}.npz',allow_pickle=False) as source:raw={key:source[key] for key in source.files}
        recomputed=full_proxy(l,batch,meta,theta.numpy(),delta.numpy(),old,loss,raw['raw_final_x'])
        status=verify_screen(screen,plan,raw,recomputed)
        assert r['solver']['success']==(status=='FULL_PROXY_PASS')
        names.append('actual_raw_native_success_full_proxy_independently_recomputed')
    else:
        assert not r['solver']['success'] and r['finite'] is None and screen['full_proxy_status']=='NOT_RUN_NORMAL_NONCONVERGENCE'
        names.append('actual_native_nonconvergence_has_no_candidate')
    if r['finite'] is not None:
        cnt=dict(greedy_regression=0,corrected=0,expected_increase=0,high_increase=0,binary_expected_increase=0,binary_high_increase=0)
        for i,m in enumerate(meta):
            before=scalar_review.scalar(a['old'][i],a['oldw'][i],m);after=scalar_review.scalar(a['after'][i],a['neww'][i],m)
            cnt['greedy_regression']+=after[1]>before[1];cnt['corrected']+=before[1]>0 and after[1]==0
            if m['critical']:
                direction=scalar_review.directions(a['old'][i],a['after'][i],m)
                cnt['expected_increase']+=direction['expected']=='CERTIFIED_INCREASE';cnt['high_increase']+=direction['high']=='CERTIFIED_INCREASE'
                cnt['binary_expected_increase']+=after[2]>before[2];cnt['binary_high_increase']+=after[3]>before[3]
        assert r['finite']['states']==4
        for key,value in cnt.items():assert r['finite']['counts'][key]==value,(key,value,r['finite']['counts'][key])
        names.append('actual_four_state_certificate_independent_scalar_risks')
    source=inspect.getsource(NativeConstructor.solve)
    assert "patch.object(py,'slsqp',self.native)" in source and 'super().solve()' in source
    assert not RUN.exists() and r['counts']['solver_calls']==1
    names.extend(['only_native_callable_replaced_all_original_solver_guards_retained','one_synthetic_solve_no_research_registration'])
    deadline(end);verify(p['bindings'],p['external'])
    write_at(PREP,'independent_native_review.json',dict(passed=True,checks=len(names),names=names,actual_native_calls=k['compiled_calls'],
        original_fake_backend_controls_separate=True,native_final_status=r['status'],research_solver_calls=0,
        research_checkpoint_reads=0,actual_7680_certificate_cells=0,seconds=monotonic()-begin))
    print(dict(independent_native_review_passed=True,checks=len(names)),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:write_at(PREP,'review_failure.json',dict(type=type(e).__name__,error=str(e)));raise
