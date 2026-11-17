"""Synthetic callback/telemetry checks; all optimizer engines are replaced by fakes."""
import ast
import hashlib
import json
from types import SimpleNamespace
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize as optimize
import scipy.optimize._slsqp_py as py
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_stream_v1.constructor import StreamedConstructor
from ..mainline_behavior_repair_stream_v1.fixtures import fixture,counts
from .constructor import TimedConstructor
from .telemetry import MemorySink,Recorder
from .event_review import parse_events
from .common import *


def forbidden(*a,**k):raise AssertionError('real solver, saved checkpoint or training forbidden in preflight')


def digest(array):
    a=np.asarray(array);return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())


def fake_engine(records,backend_records):
    marker=object()
    def backend(*args,**kwargs):
        assert len(args)==32 and not kwargs
        # The observer must preserve the exact references and in-place outputs.
        assert args[2] is backend_records['x'] and args[8] is backend_records['a']
        assert args[11] is backend_records['mode'] and args[10] is backend_records['major']
        args[11][...]=9;args[10][...]=2;args[12][0]=17
        backend_records['calls']+=1
        return marker
    def minimize(fun,x0,*args,**kwargs):
        assert not args and set(kwargs)=={'method','jac','constraints','options'}
        assert kwargs['method']=='SLSQP' and kwargs['options']==dict(maxiter=20,ftol=1e-9,disp=False)
        assert x0.dtype==np.float64 and len(x0)==2305
        objective=fun(x0);gradient=kwargs['jac'](x0)
        source=kwargs['constraints'];assert len(source)==1 and source[0]['type']=='ineq'
        cons=dict(eq=(),ineq=tuple(dict(fun=c['fun'],jac=c['jac'],args=()) for c in source))
        values=source[0]['fun'](x0);jac=source[0]['jac'](x0)
        m=len(values);n=len(x0)
        c=py._eval_constraint(x0,cons)
        a=py._eval_con_normals(x0,cons,m,n,m,0,m)
        assert np.array_equal(c,values) and np.array_equal(a[:,:n],jac) and not a[:,n].any()
        assert source[0]['jac'](x0) is jac  # Timed cache must return the original object.
        mode=np.array(0,dtype=np.int32);major=np.array(19,dtype=np.int32);work=np.zeros(3)
        backend_records.update(x=x0,a=a,mode=mode,major=major,calls=0)
        argv=[m,0,x0,np.full(n,np.nan),np.full(n,np.nan),objective,c,
              np.r_[gradient,0.],a,np.array(1e-9),major,mode,work,np.zeros(3,dtype=np.int32)]
        argv.extend(np.array(0.) for _ in range(18))
        assert py.slsqp(*argv) is marker and mode==9 and major==2 and work[0]==17
        records.append(dict(method=kwargs['method'],options=kwargs['options'],objective=objective,
                            x=digest(x0),gradient=digest(gradient),values=digest(values),Jacobian=digest(jac),
                            packed_values=digest(c),packed_Jacobian=digest(a),backend_calls=backend_records['calls']))
        return SimpleNamespace(success=False,status=9,message='synthetic engine only',nit=2,nfev=1,njev=1,
                               fun=objective,x=x0)
    return minimize,backend


class Clock:
    def __init__(self):self.value=0.
    def __call__(self):return self.value


def telemetry_checks(names):
    clock=Clock();sink=MemorySink();r=Recorder(sink,clock);r.attach(dict(evaluations=0))
    outer=r.begin('solver');clock.value=2.;pack=r.begin('Jacobian_pack')
    clock.value=5.;backend=r.begin('slsqp_backend');clock.value=10.;r.end(backend)
    clock.value=11.;r.end(pack);clock.value=13.;r.end(outer)
    t=r.summary();assert t['completed']['solver']['inclusive_seconds']==13
    assert sum(v['exclusive_seconds'] for v in t['completed'].values())==13
    assert sum(v['inclusive_seconds'] for v in t['completed'].values())>13
    parse_events('\n'.join(json.dumps(e) for e in sink.events)+'\n',True,t)
    names.extend(['nested_inclusive_not_added','exclusive_intervals_partition','independent_event_arithmetic'])
    pending=Recorder(MemorySink(),clock);pending.external_phase('solver',dict(solver_calls=1,jacobian_evaluations=1))
    pending.begin('solver');pending.begin('slsqp_backend',dict(mode_before=0))
    state=pending.sink.states[-1];assert state['solver_active'] and state['counts_complete'] is False
    assert state['stack'][-1]['stage']=='slsqp_backend'
    names.append('unreturned_backend_visible_without_claiming_internal_subprogram')
    def broken():raise RuntimeError('synthetic callback failure')
    rr=Recorder(MemorySink(),clock)
    try:rr.call('constraint_values',broken)
    except RuntimeError:pass
    else:raise AssertionError('callback failure swallowed')
    assert not rr.stack and rr.summary()['completed']['constraint_values']['failed']==1
    names.append('callback_failure_propagates_with_exit_record')
    class BrokenSink(MemorySink):
        def event(self,value):raise OSError('synthetic log failure')
    called=[]
    try:Recorder(BrokenSink(),clock).call('slsqp_backend',lambda:called.append(1))
    except OSError:pass
    else:raise AssertionError('logging failure silently ignored')
    assert not called;names.append('log_failure_prevents_underlying_call')


def main():
    start=monotonic();plan=read(PLAN);end=start+plan['preflight_seconds'];entry=freeze_design()
    c=settings();assert cells()==[f'{v}_seed{s}_cp{cp}' for cp in [0,3] for v in ['B4','B5','B6'] for s in [42,7,19]]
    learn=read(BASE/'configs/stage8c4n.json');torch.set_num_threads(1)
    names=['original_18_cell_order','original_scientific_settings_read_without_override'];cases=[]
    rng=torch.random.get_rng_state().clone()
    # Prohibit any accidental access to a real optimizer engine or a stored research checkpoint.
    with patch.object(optimize,'minimize',side_effect=forbidden) as real_min,\
         patch('torch.load',side_effect=forbidden) as load,patch('torch.save',side_effect=forbidden) as save,\
         patch.object(torch.optim.Adam,'step',side_effect=forbidden) as step:
        for variant in ['B4','B5','B6']:
            for head in ['zero','nonzero']:
                deadline(end);learner,b,meta,theta,delta,old,loss=fixture(variant,head,learn,4)
                learner.update=forbidden;before=snapshot(learner).fingerprint()
                dense_counts,wrapped_counts=counts(),counts();records=[];sink=MemorySink();recorder=Recorder(sink)
                plain=StreamedConstructor(learner,b,meta,theta,delta,old,loss,c,dense_counts,end)
                timed=TimedConstructor(learner,b,meta,theta,delta,old,loss,c,wrapped_counts,end,observer=recorder)
                for obj in [plain,timed]:
                    captures={};fake_min,fake_backend=fake_engine(records,captures)
                    originals=(original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)
                    with patch.object(original,'minimize',fake_min),patch.object(py,'slsqp',fake_backend):
                        result=obj.solve()
                        assert result.status==9 and result.success is False and result.x is obj.start
                    assert (original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)==originals
                assert records[0]==records[1] and dense_counts==wrapped_counts
                assert snapshot(learner).fingerprint()==before
                summary=recorder.summary();parse_events('\n'.join(json.dumps(e) for e in sink.events)+'\n',True,summary)
                assert set(plan['telemetry'])<=set(summary['completed']) and not summary['solver_active']
                label=variant+'_'+head
                names.extend([label+'_'+x for x in ['callback_values_bitwise_identical','original_SLSQP_arguments_unchanged',
                    'backend_array_identity_and_inplace_outputs','exact_result_identity','cache_counts_unchanged',
                    'all_hooks_restored','full_Learner_snapshot_unchanged','all_timing_stages_independently_recomputed']])
                cases.append(dict(variant=variant,head=head,synthetic_states=4,record=records[1],events=summary['events']))
        assert real_min.call_count==load.call_count==save.call_count==step.call_count==0
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_torch_RNG_unchanged')
    telemetry_checks(names)
    from .run import execute,require_authorization
    for text in [None,'','  ']:
        try:execute(text)
        except PermissionError:pass
        else:raise AssertionError('missing authorization accepted')
    assert not RUN.exists();names.append('missing_user_instruction_rejected_before_trial_creation')
    code=Path(__file__).with_name('constructor.py').read_text(encoding='utf-8')
    tree=ast.parse(code);assert not any(isinstance(n,ast.Constant) and n.value in ['maxiter','ftol','options','SLSQP'] for n in ast.walk(tree))
    names.append('observer_has_no_scientific_parameter_overrides')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(names),check_names=names,cases=cases,synthetic_only=True,
                simulated_solver_entry_calls=12,simulated_backend_calls=12,real_solver_calls=0,
                stored_checkpoint_reads=0,research_parameter_points=0,Learner_update_calls=0,
                optimizer_step_calls=0,checkpoint_saves=0,environment_replays=0,new_teacher_queries=0,
                original_bindings_unchanged=True,seconds=monotonic()-start)
    write_at(DESIGN,'implementation_checks.json',result)
    assert sum(p.stat().st_size for p in DESIGN.rglob('*') if p.is_file())<=plan['preflight_output_bytes']
    print(dict(passed=True,checks=len(names),real_solver_calls=0,seconds=result['seconds']),flush=True)


def checked_main():
    try:main()
    except BaseException as error:
        write_at(DESIGN,'implementation_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),real_solver_calls=0))
        raise


if __name__=='__main__':checked_main()
