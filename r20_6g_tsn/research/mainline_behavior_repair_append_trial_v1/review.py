"""Independent preflight review: own fixtures/autograd graph, failure path and raw journal checks."""
import ast
import json
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize as optimize
import scipy.optimize._slsqp_py as py
from .common import *
from . import runtime,run
from .audit import audit_cell
from ..mainline_behavior_repair_trial_v1 import worker as old
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_stream_v1.review import independent_fixture,graph
from ..mainline_behavior_repair_timed_trial_v1.constructor import TimedConstructor
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_timed_trial_v1.checks import fake_engine
from ..mainline_behavior_repair_append_log_v1 import supervision


def denied(*a,**k):raise AssertionError('research solver/checkpoint access forbidden during review')


def invalid_controls(names):
    source=DESIGN/'synthetic'/'B4_zero';cell='B4_seed42_cp0'
    parts=(source/'phases'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]
    raw=[json.loads(p) for p in parts]
    def control(name,states,event_suffix=b'',state_suffix=b'',normal=True):
        out=DESIGN/'independent_controls'/name
        for folder in ['phases','telemetry','cells','timing']:(out/folder).mkdir(parents=True,exist_ok=True)
        for folder in ['cells','timing']:
            (out/folder/f'{cell}.json').write_bytes((source/folder/f'{cell}.json').read_bytes())
        (out/'telemetry'/f'{cell}.jsonl').write_bytes((source/'telemetry'/f'{cell}.jsonl').read_bytes()+event_suffix)
        (out/'phases'/f'{cell}.jsonl').write_bytes(b''.join(json.dumps(s).encode()+b'\n' for s in states)+state_suffix)
        return out
    import copy
    mutations={}
    a=copy.deepcopy(raw);a[1]['state_sequence']+=1;mutations['sequence_gap']=a
    a=copy.deepcopy(raw);a[-1]['state']['counts']['solver_calls']+=1;mutations['counter_not_linked_to_event']=a
    a=copy.deepcopy(raw);a[-1]['state']['solver_since']+=1.;mutations['solver_origin_changed']=a
    a=copy.deepcopy(raw);a[2]['state']['solver_active']=False;mutations['pending_solver_marked_inactive']=a
    for name,states in mutations.items():
        out=control(name,states)
        try:audit_cell(out,cell,True)
        except AssertionError:pass
        else:raise AssertionError('independent invalid control accepted: '+name)
        names.append('independent_rejects_'+name)
    valid_tail=json.dumps(raw[-1]).encode()
    out=control('valid_JSON_without_newline',raw,state_suffix=valid_tail)
    try:audit_cell(out,cell,True)
    except AssertionError:pass
    else:raise AssertionError('partial complete JSON accepted as normal final record')
    item=audit_cell(out,cell,False)
    assert item['state_records']==len(raw) and item['partial_state_tail_bytes']==len(valid_tail)
    assert item['counts_are_lower_bounds']
    names.append('valid_partial_state_JSON_is_not_committed_or_normal_completion')
    # Also reject a valid but uncommitted event line; abnormal review keeps its byte extent.
    last_event=(source/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[-2]
    out=control('partial_event_JSON',raw,event_suffix=last_event)
    try:audit_cell(out,cell,True)
    except AssertionError:pass
    else:raise AssertionError('partial event accepted as normal')
    item=audit_cell(out,cell,False)
    assert item['partial_event_tail_bytes']==len(last_event)
    names.append('partial_event_does_not_inflate_complete_event_count')


def exceptional_adapter(entry,end,names):
    learner,b,meta,theta,delta,logits,loss=independent_fixture('B4','nonzero',read(BASE/'configs/stage8c4n.json'))
    before=snapshot(learner).fingerprint();cell='B4_seed42_cp0';out=DESIGN/'independent_exception'
    hooks=(old.main,old.OUT,old.phase,old.Constructor,old.write,old.save,old.publish,old.Learner.update,
           torch.optim.Adam.step,torch.save,original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)
    def body(c):
        counts=old.initial_counts();old.phase(c,'preparation',counts)
        obj=old.Constructor(learner,b,meta,theta,delta,logits,loss,settings(),counts,end)
        counts['solver_calls']=1;old.phase(c,'solver',counts);obj.solve()
    fmin,_=fake_engine([],{})
    class InjectedBackendError(RuntimeError):pass
    def fail(*a,**k):raise InjectedBackendError('data-free backend failure')
    try:
        with patch.object(runtime,'RUN',out),patch.object(runtime,'runtime_entry',lambda:entry),\
             patch.object(old,'main',body),patch.object(original,'minimize',fmin),patch.object(py,'slsqp',fail):
            runtime.cell_main(cell)
    except InjectedBackendError:pass
    else:raise AssertionError('adapter swallowed backend failure')
    assert hooks==(old.main,old.OUT,old.phase,old.Constructor,old.write,old.save,old.publish,old.Learner.update,
                   torch.optim.Adam.step,torch.save,original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)
    a=audit_cell(out,cell,False)
    assert a['counts_are_lower_bounds'] and not (out/'cells'/f'{cell}.json').exists()
    assert a['event_review']['completed']['slsqp_backend']['failed']==1
    assert a['event_review']['completed']['solver']['failed']==1
    assert snapshot(learner).fingerprint()==before
    names.extend(['exception_propagates_and_all_hooks_restore','failure_never_creates_complete_numeric_cell',
                  'independent_failed_backend_and_solver_events_recomputed','exception_full_live_snapshot_unchanged'])
    # Reusing the same log directory must fail before the original worker body is entered.
    called=[]
    try:
        with patch.object(runtime,'RUN',out),patch.object(runtime,'runtime_entry',lambda:entry),\
             patch.object(old,'main',lambda c:called.append(c)):runtime.cell_main(cell)
    except FileExistsError:pass
    else:raise AssertionError('old log reused')
    assert not called;names.append('old_log_reuse_rejected_before_worker')


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['preflight_review_seconds'];entry=read(DESIGN/'entry.json')
    verify(entry['bindings'],entry['external']);primary=read(DESIGN/'implementation_checks.json');assert primary['passed']
    torch.set_num_threads(1);rng=torch.random.get_rng_state().clone();names=[];audits=[]
    for variant in ['B4','B5','B6']:
        for head in ['zero','nonzero']:
            cell=f'{variant}_seed42_cp0';out=DESIGN/'synthetic'/f'{variant}_{head}'
            item=audit_cell(out,cell,True);audits.append(item)
            row=next(r for r in primary['cases'] if r['variant']==variant and r['head']==head)
            assert item['state_records']==row['journal_records'] and item['event_records']==row['events']
            assert item['last_state']['counts']==row['counts']
            names.append('full_raw_journal_and_counters_'+variant+'_'+head)
    maximum=0.;tolerance=read(BASE/'configs/mainline_behavior_repair_stream_v1.json')
    with patch.object(optimize,'minimize',side_effect=denied) as solver,patch('torch.load',side_effect=denied) as load,\
         patch.object(original,'minimize',side_effect=denied):
        for variant,head in [('B4','nonzero'),('B6','zero')]:
            deadline(end)
            l,b,meta,theta,delta,oldlogits,loss=independent_fixture(variant,head,read(BASE/'configs/stage8c4n.json'))
            before=snapshot(l).fingerprint();rec=Recorder(MemorySink());counts=old.initial_counts()
            obj=TimedConstructor(l,b,meta,theta,delta,oldlogits,loss,settings(),counts,end,observer=rec)
            u=torch.tensor(obj.start.copy())
            fn=lambda x:graph(l,b,meta,theta,obj.radius,x,loss,oldlogits)
            expect=fn(u).detach().numpy();actual=obj.values(u.numpy())['constraints']
            jac=torch.autograd.functional.jacobian(fn,u).numpy();got=obj.jacobian(u.numpy())
            assert np.allclose(actual,expect,atol=tolerance['independent_derivative_atol'],rtol=tolerance['independent_derivative_rtol'])
            assert np.allclose(got,jac,atol=tolerance['independent_derivative_atol'],rtol=tolerance['independent_derivative_rtol'])
            maximum=max(maximum,float(np.max(np.abs(got-jac))))
            assert snapshot(l).fingerprint()==before
            names.extend([variant+'_'+head+'_independent_values_and_autograd',variant+'_'+head+'_full_snapshot_unchanged'])
        exceptional_adapter(entry,end,names)
        assert solver.call_count==load.call_count==0
    invalid_controls(names)
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_torch_RNG_unchanged')
    assert run.bounded is supervision.bounded and settings()==supervision.scientific()
    names.append('frozen_supervisor_and_all_original_limits_identical')
    original_cfg=read(BASE/'configs/mainline_behavior_repair_trial_v1.json')
    assert len(cells())==18 and original_cfg['solver_seconds']==120
    assert original_cfg['scientific_attempts']==1 and original_cfg['automatic_retries']==0
    names.append('fixed_cells_one_attempt_and_120_limit_inherited')
    for mode in ['all','HARD_SOLVER_TIME_LIMIT','STATUS_INTEGRITY_ERROR','WORKING_SET_LIMIT','OUTPUT_LIMIT','None','expired']:
        paths=sorted((DESIGN/'orchestration'/mode/'supervision').glob('*.json'))
        assert len(paths)==(18 if mode=='all' else 0 if mode=='expired' else 1)
    names.append('full_orchestration_outputs_and_stop_cell_counts_independently_counted')
    tree=ast.parse(Path(__file__).with_name('runtime.py').read_text(encoding='utf-8'))
    assert not any(isinstance(n,ast.Attribute) and n.attr in {'replace','rename','unlink','truncate'} for n in ast.walk(tree))
    assert not any(isinstance(n,ast.Constant) and n.value in {'maxiter','ftol','SLSQP','reward','critic'} for n in ast.walk(tree))
    names.append('runtime_has_no_file_replacement_or_scientific_option_override')
    assert not RUN.exists();verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(names),check_names=names,raw_journal_audits=audits,
        independent_status_parser=True,independent_autograd_graph=True,max_independent_autograd_absolute_error=maximum,
        inherited_real_clock_watchdog_not_repeated=True,research_solver_calls=0,research_checkpoint_reads=0,
        research_updates=0,actual_original_research_worker_calls=0,actual_original_numeric_review_calls=0,
        original_sources_unchanged=True,synthetic_only=True,seconds=monotonic()-start)
    write_at(DESIGN,'review.json',result)
    assert sum(p.stat().st_size for p in DESIGN.rglob('*') if p.is_file())<=cfg['preflight_output_bytes']
    print(dict(passed=True,checks=len(names),max_error=maximum,research_solver_calls=0),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write_at(DESIGN,'review_failure.json',dict(passed=False,type=type(error).__name__,message=str(error)))
        raise
