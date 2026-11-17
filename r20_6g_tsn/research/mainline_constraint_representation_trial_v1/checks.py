from time import monotonic
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize as optimize
import scipy.optimize._slsqp_py as py
from .common import *
from . import runtime,run
from .proxy_review import full_proxy,own_map,verify_screen
from ..mainline_behavior_repair_trial_v1 import worker,review,constructor as native
from ..mainline_behavior_repair_stream_v1.constructor import StreamedConstructor
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_constraint_representation_adapter_v1 import bridge
from ..mainline_behavior_repair_append_log_v1 import supervision


def denied(*a,**k):raise AssertionError('research execution forbidden during entrance checks')


def main():
    cfg,entry=freeze();begin=monotonic();end=begin+cfg['preflight_seconds'];torch.set_num_threads(1)
    names=[];cases=[];rng=torch.random.get_rng_state().clone();c=settings()
    with patch.object(optimize,'minimize',side_effect=denied) as solver,patch.object(native,'minimize',side_effect=denied),\
         patch.object(py,'slsqp',side_effect=denied) as backend,patch('torch.load',side_effect=denied) as load,\
         patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied),patch('torch.save',side_effect=denied):
        for variant in ['B4','B5','B6']:
            for head in ['zero','nonzero']:
                deadline(end)
                l,b,meta,theta,delta,baseline,loss=independent_fixture(variant,head,read(BASE/'configs/stage8c4n.json'))
                before=snapshot(l).fingerprint();counts=worker.initial_counts()
                original=StreamedConstructor(l,b,meta,theta,delta,baseline,loss,c,counts,end)
                points=[original.start.copy(),original.start.copy()*.5];points[1][100]=.007
                for at,u in enumerate(points):
                    actual=original.values(u)['constraints'];oracle=full_proxy(l,b,meta,theta.numpy(),delta.numpy(),baseline,loss,u)
                    assert actual.tobytes()==oracle.tobytes(),(variant,head,at,np.max(np.abs(actual-oracle)))
                    names.append(f'{variant}_{head}_point{at}_independent_all_proxy_values_bitwise')
                assert snapshot(l).fingerprint()==before;names.append(variant+'_'+head+'_full_payload_preserved')
                cases.append(dict(variant=variant,head=head,synthetic_states=4,full_rows=original.m,points=2,maximum_value_difference=0))
        assert solver.call_count==backend.call_count==load.call_count==0
    names.append('all_real_optimizer_backend_checkpoint_and_updates_blocked')
    expected=[f'{v}_seed{s}_cp{cp}' for cp in [0,3] for v in ['B4','B5','B6'] for s in [42,7,19]]
    calls=[]
    def normal(argv,out,name,seconds,cell):
        assert argv[-2]==run.MODULE and argv[-1]==cell==name and seconds==300
        calls.append(cell);return dict(exit_code=0,stop_reason=None,synthetic_only=True)
    result=run.registered_loop(PREP/'loop/all',c,0,normal,lambda:0.)
    assert result['completed']==calls==expected and result['complete'] and result['retries']==0
    names.append('all_18_original_order_one_each_after_normal_nonconvergence_or_rejection')
    for reason in ['HARD_SOLVER_TIME_LIMIT','WORKING_SET_LIMIT','OUTPUT_LIMIT','STATUS_INTEGRITY_ERROR',None]:
        calls=[]
        def abnormal(*args):calls.append(args[-1]);return dict(exit_code=1,stop_reason=reason,synthetic_only=True)
        result=run.registered_loop(PREP/'loop'/str(reason),c,0,abnormal,lambda:0.)
        assert calls==expected[:1] and not result['completed'] and result['stop_reason']==(reason or 'WORKER_ERROR')
        names.append('one_attempt_global_stop_'+str(reason))
    result=run.registered_loop(PREP/'loop/expired',c,0,denied,lambda:5400.)
    assert result['stop_reason']=='TOTAL_EXECUTION_TIME_LIMIT' and not result['completed']
    assert run.bounded is supervision.bounded and c==supervision.scientific()
    names.extend(['total_budget_expired_starts_nothing','same_frozen_supervisor_and_settings'])
    for text in [None,'','  ']:
        try:run.execute(text)
        except PermissionError:pass
        else:raise AssertionError('missing user instruction accepted')
    names.append('no_authorization_no_directory')
    # Independent entry-path control; never uses the real RUN directory.
    fake_out=PREP/'entry_control';fake_prep=PREP/'entry_control_manifest'
    write_at(fake_prep,'delivery_manifest.json',dict(synthetic_only=True))
    synthetic_entry=dict(bindings=entry['bindings'],external=entry['external'],direct_user_authorization='SYNTHETIC_ENTRY_CONTROL',
       scientific_settings=c,frozen_preflight_hash=sha(ADAPTER/'delivery_manifest.json'),
       entrance_preflight_hash=sha(fake_prep/'delivery_manifest.json'))
    write_at(fake_out,'entry.json',synthetic_entry);captured=[]
    @contextmanager
    def fake_bridge(out,cell,value):
        assert out==fake_out and cell==expected[0] and value==synthetic_entry;captured.append('bridge');yield
    def fake_worker(cell):assert cell==expected[0];captured.append('original_worker')
    hooks=(worker.main,bridge.worker_context,review.main,review.OUT,review.write,review.check_bindings)
    with patch.object(runtime,'RUN',fake_out),patch.object(runtime,'PREP',fake_prep):
        assert runtime.entry()==synthetic_entry
        with patch.object(bridge,'worker_context',fake_bridge),patch.object(worker,'main',fake_worker):runtime.cell_main(expected[0])
        write_at(fake_out,'execution.json',dict(completed=[],complete=False))
        def fake_numeric_review():
            assert review.OUT==fake_out;review.check_bindings(synthetic_entry['bindings'])
            review.write('review.json',dict(passed=True,synthetic_only=True));captured.append('original_numeric_review')
        with patch.object(review,'main',fake_numeric_review),patch.object(review,'load_metadata',lambda:([],[])),\
             patch.object(runtime,'representation_review',lambda meta,end:[]):runtime.review_main()
    assert hooks==(worker.main,bridge.worker_context,review.main,review.OUT,review.write,review.check_bindings)
    assert captured==['bridge','original_worker','original_numeric_review']
    names.extend(['registered_entry_hashes_and_settings_verified','worker_delegates_frozen_bridge_without_synthetic_switch',
                  'original_numeric_review_positional_binding_redirect','all_temporary_hooks_restored'])
    for field,value in [('direct_user_authorization',''),('frozen_preflight_hash','0'*64),('entrance_preflight_hash','0'*64),('scientific_settings',{})]:
        out=PREP/'invalid_entry'/field;bad=deepcopy(synthetic_entry);bad[field]=value;write_at(out,'entry.json',bad)
        with patch.object(runtime,'RUN',out),patch.object(runtime,'PREP',fake_prep):
            try:runtime.entry()
            except (PermissionError,AssertionError):pass
            else:raise AssertionError('entry mismatch accepted')
        names.append('entry_reject_'+field)
    # Fixed scalar controls of the independent full gate, separate from numerical tests.
    plan=dict(original_rows=6,relations=[dict(expected_row=1,retained_high_row=2)])
    for label,full in [('pass',np.zeros(6)),('reject',np.array([0.,0.,0.,-1e-15,0.,0.]))]:
        status='FULL_PROXY_PASS' if label=='pass' else 'REJECT_FULL_PROXY'
        screen=dict(full_proxy_status=status,proposal_branch_permission=label=='pass')
        assert verify_screen(screen,plan,dict(raw_final_x=np.zeros(2305),full_proxy=full),full.copy())==status
        names.append('independent_exact_zero_gate_'+label)
    for label,full,recomputed in [('bit_change',np.zeros(6),np.array([1e-15,0,0,0,0,0.])),
                                 ('nonfinite',np.full(6,np.nan),np.full(6,np.nan)),
                                 ('implied_violation',np.array([0.,-1e-15,0.,0.,0.,0.]),np.array([0.,-1e-15,0.,0.,0.,0.]))]:
        try:verify_screen(dict(full_proxy_status='FULL_PROXY_PASS',proposal_branch_permission=True),plan,
                          dict(raw_final_x=np.zeros(2305),full_proxy=full),recomputed)
        except ValueError:pass
        else:raise AssertionError('independent screen corrupt control accepted')
        names.append('independent_screen_reject_'+label)
    assert torch.equal(rng,torch.random.get_rng_state()) and not RUN.exists();names.extend(['global_torch_RNG_preserved','real_RUN_not_created'])
    verify(entry['bindings'],entry['external']);deadline(end)
    write_at(PREP,'checks.json',dict(passed=True,checks=len(names),names=names,cases=cases,expected_cells=expected,
       actual_research_worker_calls=0,actual_research_numeric_review_calls=0,research_solver_calls=0,research_checkpoint_reads=0,
       research_parameter_points=0,research_updates=0,synthetic_only=True,seconds=monotonic()-begin))
    files=sorted(p for p in PREP.rglob('*') if p.is_file())
    write_at(PREP,'primary_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external']))
    print(dict(passed=True,checks=len(names),real_solver_calls=0))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_at(PREP,'failure.json',dict(type=type(e).__name__,error=str(e)));raise
