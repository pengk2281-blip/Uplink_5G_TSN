"""Data-free integration tests. Original research worker body and optimizer engine blocked."""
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
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,new_audit
from ..mainline_behavior_repair_stream_v1.fixtures import fixture
from ..mainline_behavior_repair_stream_v1.constructor import StreamedConstructor
from ..mainline_behavior_repair_timed_trial_v1.checks import fake_engine,forbidden
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader
from ..mainline_behavior_repair_append_log_v1 import supervision


def original_hooks():
    return (old.main,old.OUT,old.write,old.save,old.phase,old.Constructor,old.publish,old.Learner.update,
            torch.optim.Adam.step,torch.save,original.minimize,py.slsqp,py._eval_constraint,py._eval_con_normals)


def test_case(out,variant,head,end,entry,names):
    learner,b,meta,theta,delta,logits,loss=fixture(variant,head,read(BASE/'configs/stage8c4n.json'),4)
    before=snapshot(learner).fingerprint();records=[];reference_counts=old.initial_counts()
    reference_counts['solver_calls']=1
    reference=StreamedConstructor(learner,b,meta,theta,delta,logits,loss,settings(),reference_counts,end)
    fmin,backend=fake_engine(records,{})
    with patch.object(original,'minimize',fmin),patch.object(py,'slsqp',backend):ref_result=reference.solve()
    captures={};fmin,backend=fake_engine(records,{})
    cell=f'{variant}_seed42_cp0';hooks=original_hooks()
    def synthetic_body(actual_cell):
        assert actual_cell==cell and old.OUT==out
        counts=old.initial_counts();old.phase(cell,'preparation',counts)
        obj=old.Constructor(learner,b,meta,theta,delta,logits,loss,settings(),counts,end)
        old.write('setup/'+cell+'.json',dict(synthetic_only=True,n=obj.n if hasattr(obj,'n') else len(theta)))
        counts['solver_calls']+=1;old.phase(cell,'solver',counts)
        result=obj.solve();captures.update(result=result,constructor=obj)
        assert result.status==ref_result.status==9 and not result.success and result.x is obj.start
        # Exercise actual publication guard without touching the learner.
        audit=new_audit()
        assert old.publish(learner,snapshot(learner),certified=False,parent_hash=before,
            planned_rng_after=learner.rng.get_state(),audit=audit) is False
        for fn in [lambda:old.publish(None,None,certified=True),lambda:learner.update(None),
                   lambda:learner.opt.step(),lambda:torch.save(None,out/'forbidden.pt')]:
            try:fn()
            except AssertionError:pass
            else:raise AssertionError('training/publication guard bypassed')
        old.save('synthetic_arrays/'+cell+'.npz',dict(start=obj.start))
        old.phase(cell,'certificate',counts)
        old.write('cells/'+cell+'.json',dict(counts=counts,synthetic_only=True,status='SYNTHETIC_NONCONVERGENCE'))
        old.phase(cell,'complete',counts)
        captures['counts']=counts
    with patch.object(runtime,'RUN',out),patch.object(runtime,'runtime_entry',lambda:entry),\
         patch.object(old,'main',synthetic_body),patch.object(original,'minimize',fmin),patch.object(py,'slsqp',backend):
        runtime.cell_main(cell)
    assert original_hooks()==hooks
    assert records[0]==records[1] and reference_counts==captures['counts']
    assert snapshot(learner).fingerprint()==before
    reader=StatusReader(out/'phases'/f'{cell}.jsonl');journal=reader.finish(True)
    independent=audit_cell(out,cell,True)
    assert journal['last_state']==independent['last_state']
    assert journal['records']==independent['state_records']
    assert not list(out.rglob('*.tmp')) and not list(out.rglob('*.pt'))
    assert not list((out/'phases').glob('*.json'))
    with np.load(out/'synthetic_arrays'/f'{cell}.npz',allow_pickle=False) as arrays:
        assert np.array_equal(arrays['start'],captures['constructor'].start)
    for feature in ['objective_gradient_values_Jacobian_identical','all_original_counters_identical',
                    'full_live_snapshot_preserved','original_hooks_restored','complete_journal_independently_linked',
                    'exclusive_IO_redirect_without_checkpoint_or_replace','publication_training_guards']:
        names.append(variant+'_'+head+'_'+feature)
    return dict(variant=variant,head=head,states=4,reference_and_adapted_record=records[1],
                counts=captures['counts'],journal_records=journal['records'],events=independent['event_records'],
                synthetic_only=True)


def review_redirect(out,entry,names):
    from ..mainline_behavior_repair_trial_v1 import review as reviewer
    cell='B4_seed42_cp0';hooks=(reviewer.main,reviewer.OUT,reviewer.write,reviewer.check_bindings)
    write_at(out,'execution.json',dict(completed=[cell]))
    write_at(out,'supervision/'+cell+'.json',dict(exit_code=0,stop_reason=None))
    def synthetic_review():
        assert reviewer.OUT==out
        reviewer.check_bindings(entry['bindings'])  # Preserve original positional signature.
        reviewer.write('review.json',dict(passed=True,synthetic_only=True,new_solver_calls=0))
    with patch.object(runtime,'RUN',out),patch.object(runtime,'runtime_entry',lambda:entry),\
         patch.object(reviewer,'main',synthetic_review):runtime.review_main()
    assert hooks==(reviewer.main,reviewer.OUT,reviewer.write,reviewer.check_bindings)
    r=read(out/'telemetry_review.json')
    assert r['passed'] and len(r['cells'])==1 and r['cells'][0]['normal_return']
    names.extend(['reviewer_positional_binding_redirect','reviewer_original_hooks_restored',
                  'numeric_review_redirect_separate_from_event_review'])


def orchestration_tests(entry,names):
    expected=cells();c=settings();rows=[]
    def fake(argv,out,name,seconds,cell):
        assert argv[-1]==cell==name and argv[-2]==run.MODULE and seconds==c['cell_seconds']
        rows.append(cell)
        return dict(exit_code=0,stop_reason=None,synthetic_only=True,status='normal nonconvergence')
    e=run.registered_loop(DESIGN/'orchestration'/'all',c,0.,fake,lambda:0.)
    assert e['completed']==rows==expected and e['complete'] and e['retries']==0
    names.append('normal_nonconvergence_follows_all_original_18_cells_once')
    for reason in ['HARD_SOLVER_TIME_LIMIT','STATUS_INTEGRITY_ERROR','WORKING_SET_LIMIT','OUTPUT_LIMIT',None]:
        rows=[]
        def stopped(*args):
            rows.append(args[-1]);return dict(exit_code=1,stop_reason=reason,synthetic_only=True)
        e=run.registered_loop(DESIGN/'orchestration'/str(reason),c,0.,stopped,lambda:0.)
        assert rows==expected[:1] and e['completed']==[] and not e['complete']
        assert e['stop_reason']==(reason or 'WORKER_ERROR')
        names.append('single_attempt_stops_'+str(reason))
    e=run.registered_loop(DESIGN/'orchestration'/'expired',c,0.,forbidden,lambda:5400.)
    assert e['stop_reason']=='TOTAL_EXECUTION_TIME_LIMIT' and not e['completed']
    names.append('expired_total_budget_starts_no_child')
    assert run.bounded is supervision.bounded
    assert settings()==supervision.scientific()
    names.extend(['same_frozen_supervisor_object','same_original_scientific_and_resource_settings'])


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['preflight_seconds'];entry=freeze_design()
    torch.set_num_threads(1);names=[];cases=[];rng=torch.random.get_rng_state().clone()
    assert cells()==[f'{v}_seed{s}_cp{cp}' for cp in [0,3] for v in ['B4','B5','B6'] for s in [42,7,19]]
    names.append('fixed_original_18_cells')
    with patch.object(optimize,'minimize',side_effect=forbidden) as solver,\
         patch('torch.load',side_effect=forbidden) as load:
        for variant in ['B4','B5','B6']:
            for head in ['zero','nonzero']:
                deadline(end);cases.append(test_case(DESIGN/'synthetic'/f'{variant}_{head}',variant,head,end,entry,names))
        review_redirect(DESIGN/'synthetic'/'B4_zero',entry,names)
        orchestration_tests(entry,names)
        assert solver.call_count==load.call_count==0
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_torch_RNG_unchanged')
    for text in [None,'','  ']:
        try:run.execute(text)
        except PermissionError:pass
        else:raise AssertionError('missing direct instruction accepted')
    assert not RUN.exists();names.append('missing_authorization_rejected_before_research_directory_creation')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(names),check_names=names,cases=cases,synthetic_only=True,
        simulated_solver_entries=12,simulated_backend_calls=12,actual_original_research_worker_calls=0,
        actual_original_numeric_review_calls=0,research_solver_calls=0,research_checkpoint_reads=0,
        research_parameter_points=0,research_updates=0,environment_replays=0,new_teacher_queries=0,
        live_publications=0,optimizer_steps=0,checkpoint_saves=0,original_bindings_unchanged=True,
        original_120_watchdog_inherited_not_repeated=True,seconds=monotonic()-start)
    write_at(DESIGN,'implementation_checks.json',result)
    assert sum(p.stat().st_size for p in DESIGN.rglob('*') if p.is_file())<=cfg['preflight_output_bytes']
    print(dict(passed=True,checks=len(names),research_solver_calls=0,seconds=result['seconds']),flush=True)


def checked_main():
    try:main()
    except BaseException as error:
        write_at(DESIGN,'implementation_failure.json',dict(passed=False,type=type(error).__name__,message=str(error)))
        raise


if __name__=='__main__':checked_main()
