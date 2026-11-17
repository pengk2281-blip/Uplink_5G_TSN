from time import monotonic
import torch
from .common import *
from .adapter import solve_and_advance
from ..mainline_continuous_proof_guard_v1.origin import IssuedOrigin
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession,CurrentOrigin
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_continuous_correction_trial_v1.counts import initial_counts
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader

def controls():
    torch.set_num_threads(1);l,b,m,pairs=fixture(warm=True);session=ShadowSession(l);counts=initial_counts();sink=MemorySink();observer=GuardRecorder(sink)
    observer.external_phase('preparation',counts);observer.external_phase('solver',counts);outer=observer.begin('solver')
    target=dict(global_index=0,active_index=0,q=0,bad=[1],good=[0],old_regret='1',score=0.,infinite_score=False)
    names=[];records=[]
    for n in [0,1]:
        origin=IssuedOrigin(session,b,m,pairs,counts,generation=n,source_kind='synthetic')
        step,record=solve_and_advance(origin,target,out=PREP/f'step{n+1}',cell='B5_seed123_cp0',observer=observer,end=monotonic()+180,synthetic_only=True)
        assert record['adopted'] and session.generation==n+1 and record['genuine_current_issued_object_used']
        records.append(record)
    names.append('public_API_two_native_solved_current_issued_safe_steps')
    legacy=CurrentOrigin(session,b,m,pairs,counts,generation=2,source_kind='synthetic')
    try:solve_and_advance(legacy,target,out=PREP/'legacy_rejected',cell='B5_seed123_cp0',observer=observer,end=monotonic()+180,synthetic_only=True)
    except TypeError as exc:assert 'current-issued' in str(exc)
    else:raise AssertionError('legacy unchecked issuance API accepted')
    assert not (PREP/'legacy_rejected').exists();names.append('legacy_origin_rejected_before_solver')
    assert 0<records[0]['shared_iteration_cost']<records[1]['shared_iteration_cost']<=200
    names.append('public_API_shared_iteration_budget_not_reset')
    counts['continuous_iterations']=200
    next_origin=IssuedOrigin(session,b,m,pairs,counts,generation=2,source_kind='synthetic')
    try:solve_and_advance(next_origin,target,out=PREP/'budget_rejected',cell='B5_seed123_cp0',observer=observer,end=monotonic()+180,synthetic_only=True)
    except TimeoutError as exc:assert 'budget exhausted' in str(exc)
    else:raise AssertionError('exhausted public step was solved')
    assert not (PREP/'budget_rejected').exists();names.append('public_API_exhausted_budget_rejected_before_solver')
    counts['continuous_iterations']=records[-1]['shared_iteration_cost']
    observer.end(outer);observer.external_phase('complete',counts)
    reader=StatusReader(PREP/'unused')
    for seq,state in enumerate(sink.states,1):reader.accept(dict(state_sequence=seq,state=state))
    assert reader.closed_solver;names.append('public_API_continuous_solver_clock_integrity')
    session.validate_live();names.append('public_API_actual_learner_unchanged')
    return dict(passed=True,checks=len(names),names=names,records=records,counts=counts,new_real_solver_calls=0,synthetic_only=True)

def main():
    if PREP.exists():raise FileExistsError('one issued adapter integration preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='ISSUED_CONTINUOUS_ADAPTER_INTEGRATION_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc),synthetic_only=True));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
