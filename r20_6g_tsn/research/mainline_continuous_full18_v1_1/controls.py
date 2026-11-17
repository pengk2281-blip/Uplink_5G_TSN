from time import monotonic
from unittest.mock import patch
import torch
from .common import *
from .counts import initial_counts
from .adapter import solve_and_advance
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession
from ..mainline_fast_current_origin_v1.origin import FastIssuedOrigin
from ..mainline_continuous_full18_v1.target import select_original
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader

def controls():
    torch.set_num_threads(1);names=[];l,b,m,pairs=fixture(warm=False);counts=initial_counts();session=ShadowSession(l)
    origin=FastIssuedOrigin(session,b,m,pairs,counts,generation=0,source_kind='synthetic');sink=MemorySink();observer=GuardRecorder(sink)
    observer.external_phase('preparation',counts)
    target,_,_=select_original(origin,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True)
    t=target['target'];assert origin.packet['logits_before'][t['global_index'],t['q']]==origin.packet['logits_before'][t['global_index'],t['bad'][0]]
    names.append('zero_initial_gap_fixture_explicit')
    observer.external_phase('solver',counts);frame=observer.begin('solver')
    step,record=solve_and_advance(origin,t,out=PREP/'zero_gap',cell='B5_seed123_cp0',observer=observer,end=monotonic()+180,synthetic_only=True)
    solver=read(PREP/'zero_gap/solver/solver.json')
    assert record['adopted'] and step.payload['finite']['status']=='SAFE_CORRECTION'
    assert solver['terminal_after_restoration'] and len(solver['stages'])==1 and counts['continuous_target_solver_calls']==0
    names.append('already_safe_terminal_skips_target_native_stage')
    assert step.payload['finite']['norm_safe'] and step.payload['finite']['objectives_safe'];names.append('early_return_preserves_complete_actual_certificate')
    observer.end(frame);observer.external_phase('complete',counts);reader=StatusReader(PREP/'unused')
    for n,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=n,state=s))
    assert reader.closed_solver;names.append('early_return_continuous_clock_integrity')
    from ..mainline_continuous_issued_adapter_v1 import controls as original
    with patch.object(original,'IssuedOrigin',FastIssuedOrigin),patch.object(original,'solve_and_advance',solve_and_advance),\
         patch.object(original,'initial_counts',initial_counts),patch.object(original,'PREP',PREP/'negative_gap'):
        integration=original.controls()
    write_at(PREP,'negative_gap_integration.json',integration);names.append('negative_gap_two_native_steps_and_shared_budget_unchanged')
    assert len(CELLS)==18 and RECOVERED==CELLS[:3];names.append('three_common_prefixes_and15_first_runs')
    for cell in RECOVERED:
        from .recovery import source_prefix
        c,mark,_=source_prefix(cell);assert mark['iteration'] in [19,13,66] and c['continuous_target_solver_calls']==0
    names.append('source_mode0_prefixes_have_no_target_stage_cost')
    return dict(passed=True,checks=len(names),names=names,synthetic_counts=counts,new_real_solver_calls=0)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one early-terminal repair preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='EARLY_TERMINAL_REPAIR_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
