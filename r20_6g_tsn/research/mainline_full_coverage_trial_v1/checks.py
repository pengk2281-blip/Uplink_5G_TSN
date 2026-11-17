from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from . import bridge,runtime
from ..mainline_zero_guard_trial_v1 import telemetry
from .constructor import TrialConstructor as GuardedConstructor
from ..mainline_zero_guard_adapter_v1.backend import kernel,COUNTERS
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
import json
from ..mainline_signed_cache_marshal_adapter_v1_1.controls import source_control
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_interior_guard_v1.review import own
from ..mainline_baseline_cache_trial_v1 import runtime as archives

def forbidden(*a,**kw):raise AssertionError('research execution forbidden in entrance check')

def telemetry_checks(names):
    first=dict.fromkeys(COUNTERS,0);second=dict(first,qr_calls=1,eligible=1,fast_columns=1,skipped_sum_terms=1)
    snapshots=iter([first,second]);sink=MemorySink();obs=telemetry.GuardRecorder(sink);marker=object();arg=np.zeros(2)
    def fn(value):
        assert value is arg;value[0]=17.;return marker
    with patch.object(telemetry,'kernel',lambda:fn),patch.object(telemetry,'counters',lambda x:next(snapshots)):
        assert obs.call('slsqp_backend',fn,arg,details=dict(mode_before=0),after=lambda:dict(mode_after=1)) is marker
    enter,exit=sink.events;assert enter['details']['mode_before']==0 and enter['details']['guard_counters_before']==first
    assert exit['after']['mode_after']==1 and exit['after']['guard_counters_after']==second and exit['after']['guard_counter_delta']==second
    assert arg[0]==17. and not obs.stack
    names.extend(('guard_read_only_snapshots','argument_identity_and_inplace_output_preserved','original_return_marker_preserved','mode_details_and_delta_preserved'))
    sink=MemorySink();obs=telemetry.GuardRecorder(sink)
    def broken():raise RuntimeError('synthetic native failure')
    with patch.object(telemetry,'kernel',lambda:broken),patch.object(telemetry,'counters',lambda x:first):
        try:obs.call('slsqp_backend',broken)
        except RuntimeError:pass
        else:raise AssertionError('native exception swallowed')
    assert not obs.stack and sink.events[-1]['error']=='RuntimeError' and not sink.events[-1]['after']
    names.extend(('native_exception_propagates','missing_after_not_fabricated'))
    obs=telemetry.GuardRecorder(MemorySink())
    with patch.object(telemetry,'kernel',lambda:fn):
        try:obs.call('slsqp_backend',broken)
        except ValueError:pass
        else:raise AssertionError('wrong backend accepted')
    names.append('wrong_native_callable_rejected')

def main():
    start=monotonic();cfg=configuration();end=start+cfg['preflight_seconds'];e=read(PREP/'entry.json');names=[]
    parent_counts={k:read(ADAPTER/f)['checks'] for k,f in [('primary','implementation_checks.json'),('review','review.json')]}
    source_control(names)
    from .coverage_controls import check_budget
    check_budget(names)
    torch.set_num_threads(1);rng=torch.random.get_rng_state().clone()
    with patch('torch.load',side_effect=forbidden) as load,patch('torch.save',side_effect=forbidden),\
         patch.object(torch.optim.Adam,'step',side_effect=forbidden),patch.object(worker.Learner,'update',side_effect=forbidden):
        for variant in cfg['variants']:
            l,b,m,t,d,z,loss=make(variant,'nonzero',read(BASE/'configs/stage8c4n.json'),9);snap=snapshot(l).fingerprint()
            obj=GuardedConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),
                cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings']['r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'],synthetic_only=True)
            u=obj.start.copy();v=obj.represented_values(u,lambda q:obj.values(q)['constraints']);obj.represented_J(u,obj.jacobian)
            rec={};arr={}
            with patch.object(archives,'write_at',lambda out,n,x:rec.update({n:x})),patch.object(archives,'save_at',lambda out,n,x:arr.update({n:x})),\
                 patch.object(runtime,'write_at',lambda out,n,x:rec.update({n:x})):
                archives.archive_runtime(PREP,obj.cell,obj);archives.archive_interior(PREP,obj.cell,obj);archives.archive_baseline(PREP,obj.cell,obj)
                runtime.archive_guard(PREP,obj.cell,obj)
            record=rec['interior_runtime/'+obj.cell+'.json'];a=arr['interior_runtime/'+obj.cell+'.npz']
            expected,eta=own(a['unshifted'],a['indices'],settings()['ftol'])
            assert v.tobytes()==a['guarded'].tobytes()==expected.tobytes() and eta==record['plan']['guard']
            assert record['cache_matches_signed_cache'] and not record['cache_is_final_x'] and record['new_calculations']==0
            baseline=rec['baseline_runtime/'+obj.cell+'.json'];guard=rec['guard_runtime/'+obj.cell+'.json']
            assert baseline['table_hash']==obj.baseline_table.hash and baseline['new_calculations']==0
            assert guard['plan']==obj.plan['guarded_backend'] and guard['native_calls']==0 and all(x==0 for x in guard['counter_delta'].values())
            assert guard['environment_changes']==guard['counter_resets']==0 and guard['existing_counters_only']
            obj.final_x=u.copy()
            with patch.object(archives,'write_at',lambda out,n,x:rec.update({n:x})),patch.object(archives,'save_at',lambda out,n,x:arr.update({n:x})):
                archives.archive_interior(PREP,obj.cell,obj)
            assert rec['interior_runtime/'+obj.cell+'.json']['cache_is_final_x']
            assert snapshot(l).fingerprint()==snap and obj.native.calls==obj.native_calls_before
            runtime.archive_exp(PREP,obj.cell,obj)
            er=read(PREP/'exp_runtime'/f'{obj.cell}.json');counts=er['counts']
            assert er['plan']==read(ADAPTER/'implementation_checks.json')['cases'][0]['exp_reuse'] and er['new_archive_calculations']==0 and not er['memo_retained']
            assert counts['evaluations']==er['signed_value_calls'] and counts['requests']==counts['calls']+counts['hits']
            assert counts['hits']>0 and not obj.exp_record['persistent_memos']
            names.extend(variant+'_'+s for s in ('exp_constructor_actual_reached','exp_counts_and_ephemeral_only','exp_archive_without_new_calculation'))
            decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
            assert decoded==obj.plan and digest(decoded)==obj.plan_hash
            runtime.archive_cache(PREP,obj.cell,obj)
            cr=read(PREP/'cache_runtime'/f'{obj.cell}.json')
            assert cr['plan']==decoded['cache_marshal']==read(ADAPTER/'implementation_checks.json')['cases'][0]['cache_marshal']
            assert cr['serializations']==obj.observer.totals['signed_cache_binding']['calls']>0
            assert cr['new_archive_calculations']==0 and not cr['fingerprint_cached'] and not cr['global_marshal_changed']
            names.extend(variant+'_'+s for s in ('whole_JSON_plan_digest_roundtrip','actual_cache_constructor_reached',
                'full_cache_stage_accounting','cache_archive_existing_counts_only'))
            control=obj.initial_builtin_control
            assert control['passed'] and control['controls']==1 and control['complete_fields']==22
            assert control['candidate_digest']==control['builtin_digest']==obj.source_binding
            assert control['preparation_only'] and control['new_forward_or_J_or_parameter_points']==0
            runtime.archive_marshal(PREP,obj.cell,obj)
            mr=read(PREP/'marshal_runtime'/f'{obj.cell}.json')
            assert mr['plan']==obj.marshal_record and mr['serializations']==mr['binary_binding_checks']>0
            assert mr['new_archive_calculations']==0 and mr['complete_root_each_call'] and not mr['global_marshal_changed']
            names.extend(variant+'_'+s for s in ('initial_full_builtin_digest_equal','control_only_once_before_solver',
                'zero_extra_policy_J_or_parameter_points','serialization_count_equals_full_binary_checks','marshal_archive_no_calculation'))
            names.extend(variant+'_'+k for k in ('baseline_table_archived','Fraction_interior_endpoint','exact_cache_point_binding',
                'missing_final_not_claimed_final','explicit_final_binding','guarded_backend_identity','zero_guard_and_native_calls',
                'archive_no_new_forward_or_J','whole_live_payload_preserved'))
        telemetry_checks(names)
        for bad in ('B4_seed1_cp0','B4_seed42_cp6'):
            try:bridge.admission(PREP,bad,e,True)
            except ValueError:pass
            else:raise AssertionError('outside scope admitted')
            names.append('unregistered_'+bad)
        bridge.admission(PREP,cells()[0],e,True);names.append('registered_synthetic_stage_allowed')
        for out,entry,synthetic in ((RUN,e,False),(PREP,{**e,'stage':'RESEARCH'},True),(PREP.parent/'unregistered_guard_entrance',e,True)):
            try:bridge.admission(out,cells()[0],entry,synthetic)
            except (PermissionError,ValueError):pass
            else:raise AssertionError('unregistered stage/output admitted')
        names.extend(('research_before_registration_denied','forged_stage_denied','wrong_output_denied'))
        assert load.call_count==0 and torch.equal(rng,torch.random.get_rng_state()) and kernel().calls==0
    from .observation_controls import check_observations
    with patch('torch.load',side_effect=forbidden),patch('torch.save',side_effect=forbidden),\
         patch.object(torch.optim.Adam,'step',side_effect=forbidden),patch.object(worker.Learner,'update',side_effect=forbidden):
        check_observations(names,end,e)
    names.append('zero_checkpoint_or_solver_or_training_and_RNG_preserved')
    verify(e['bindings'],e['external']);deadline(end)
    write_at(PREP,'checks.json',dict(passed=True,checks=len(names),names=names,seconds=monotonic()-start,
        parent_adapter_counts=parent_counts,research_checkpoint_reads=0,research_solver_calls=0,research_registered=False))
    write_at(PREP,'decision.json',dict(status=ENTRANCE,checks=len(names),training_permission=False,research_registered=False))
    seal(PREP,e);print(dict(entrance_passed=True,checks=len(names),research_executed=False),flush=True)

if __name__=='__main__':main()
