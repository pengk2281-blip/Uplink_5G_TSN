from time import monotonic
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np,torch
from .common import *
from .counts import initial_counts
from .constructor import ProgressConstructor,fixed_selection,common_gap
from .domain import ProgressDomain,progress_values,progress_J
from ..mainline_current_origin_chain_v1_2.origin import CurrentOrigin,ShadowSession
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader

def controls():
    torch.set_num_threads(1);names=[]
    c=np.array([.3,.5,.2,.7]);J=np.array([[1.,2.],[3.,4.],[5.,6.],[7.,8.]])
    sigma=np.array([2.,3.,4.,5.]);rows=np.array([1],dtype=np.int64);scale=.2;zeta=.4
    out=progress_values(c,zeta,sigma,rows,scale);jac=progress_J(J,sigma,rows,scale)
    assert np.array_equal(out[-2:],c[-2:]) and not jac[-2:,-1].any()
    names.append('target_auxiliary_never_relaxes_norm')
    for col in range(3):
        h=1e-6;direction=np.eye(3)[col]
        def fun(v):return progress_values(c+J@v[:-1],zeta+v[-1],sigma,rows,scale)
        assert np.allclose((fun(h*direction)-fun(-h*direction))/(2*h),jac[:,col],atol=1e-9)
    names.append('augmented_target_all_columns_derivative')
    assert out[0]==c[0]/sigma[0] and out[1]<c[1]/sigma[1]
    names.append('target_auxiliary_tightens_only_fixed_target_rows')
    # Complete synthetic actual constructor -> native solver -> current certificate
    # -> adoption -> next current Adam. No research point is inspected here.
    l,b,m,pairs=fixture(warm=True);counts=initial_counts();session=ShadowSession(l)
    origin=CurrentOrigin(session,b,m,pairs,counts,generation=0,source_kind='synthetic')
    target=dict(global_index=0,active_index=0,q=0,bad=[1],good=[0],old_regret='1',score=0.,infinite_score=False)
    memory=MemorySink();observer=GuardRecorder(memory);observer.external_phase('preparation',counts)
    observer.external_phase('solver',counts);outer=observer.begin('solver')
    with fixed_selection(target):
        obj=ProgressConstructor(origin,settings(),counts,monotonic()+180,observer=observer,cell='B5_seed123_cp0',
            proxy_source_hash=sha(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=True)
        assert obj.target_margin<0 and obj.terminal_margin>0
        assert obj.target_record['target']['global_index']==0 and obj.target_record['selection']['analytic_actions']==0
        names.extend(['negative_intermediate_threshold_and_positive_terminal_distinct','fixed_target_without_new_search'])
        domain=ProgressDomain(obj,PREP/'synthetic_solver',200);u,solver=domain.solve();obj.started=None
        candidate=obj.signed_values(u)['theta'].numpy().copy()
        write_at(PREP,'synthetic_solver_summary.json',solver)
        assert solver['structural_gate_pass'] and common_gap(obj.signed_values(u)['logits'],target)>origin.packet['logits_before'][0,0]-origin.packet['logits_before'][0,1]
        names.append('actual_joint_current_state_constructor_native_progress')
    step=origin.evaluate(candidate,claim=origin.token,out=PREP/'synthetic_certificate',name='B5_seed123_cp0',end=monotonic()+120)
    write_at(PREP,'synthetic_certificate.json',step.payload['finite'])
    assert step.payload['finite']['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION')
    names.append('independent_actual_gate_still_required_after_solver')
    origin.advance_shadow(step)
    successor=CurrentOrigin(session,b,m,pairs,counts,generation=1,source_kind='synthetic')
    assert not np.array_equal(origin.packet['Adam_delta'],successor.packet['Adam_delta'])
    names.append('joint_solver_candidate_adopts_before_next_current_Adam')
    with fixed_selection(target):
        obj2=ProgressConstructor(successor,settings(),counts,monotonic()+180,observer=observer,cell='B5_seed123_cp0',
            proxy_source_hash=sha(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=True)
        dom2=ProgressDomain(obj2,PREP/'synthetic_solver_step2',200-counts['continuous_iterations'])
        u2,solver2=dom2.solve();obj2.started=None;candidate2=obj2.signed_values(u2)['theta'].numpy().copy()
    step2=successor.evaluate(candidate2,claim=successor.token,out=PREP/'synthetic_certificate_step2',name='B5_seed123_cp0',end=monotonic()+120)
    assert step2.payload['finite']['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION')
    successor.advance_shadow(step2);assert session.generation==2
    names.append('two_joint_solved_safe_steps_adopt_and_handoff')
    successor=CurrentOrigin(session,b,m,pairs,counts,generation=2,source_kind='synthetic')
    observer.begin('continuous_step');frame=observer.stack[-1];observer.end(frame)
    observer.end(outer);observer.external_phase('complete',counts)
    reader=StatusReader(PREP/'unused')
    for sequence,s in enumerate(memory.states,1):reader.accept(dict(state_sequence=sequence,state=s))
    assert reader.closed_solver and not reader.active
    names.append('one_active_chain_clock_covers_multiple_step_frames')
    fake=ProgressDomain.__new__(ProgressDomain);fake.o=type('Fake',(),dict(guard=lambda s:None,counts={'restoration_objective_calls':999,'continuous_target_objective_calls':0}))()
    fake.phase='target_progress';fake.objective_calls=0;assert fake.objective(np.array([0.,1.]))==-1.
    fake.phase='restoration'
    try:fake.objective(np.array([0.,1.]))
    except TimeoutError as exc:assert 'shared continuous scalar' in str(exc)
    else:raise AssertionError('scalar cap was reset')
    names.append('scalar_budget_shared_between_steps_and_stages')
    assert counts['continuous_iterations']==solver['iterations']+solver2['iterations']<=200
    names.append('iteration_cost_accumulates_without_per_step_reset')
    # Bound threshold changes must be rejected before a numerical callback.
    with fixed_selection(target):
        # A new origin is explicitly selected; no old certificate is reused.
        second=ProgressConstructor(successor,settings(),counts,monotonic()+180,observer=observer,cell='B5_seed123_cp0',
            proxy_source_hash=sha(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=True)
        second.target_margin+=.1
        try:second.bound()
        except ValueError:pass
        else:raise AssertionError('intermediate threshold tamper accepted')
    names.append('current_threshold_tamper_rejected')
    return dict(passed=True,checks=len(names),names=names,synthetic_counts=counts,research_executed=False)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one continuous correction preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='CONTINUOUS_CORRECTION_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
