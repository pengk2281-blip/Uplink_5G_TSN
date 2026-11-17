from time import monotonic
from unittest.mock import patch
import torch
from .common import *
from .target import select_original
from .runtime import public_step
from ..mainline_continuous_correction_trial_v1.counts import initial_counts
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_fast_current_origin_v1.origin import FastIssuedOrigin
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader

def controls():
    torch.set_num_threads(1);names=[]
    assert len(CELLS)==len(set(CELLS))==18
    assert CELLS==[f'{v}_seed{s}_cp{c}' for c in [0,3] for v in ['B4','B5','B6'] for s in [42,7,19]]
    names.append('all18_original_order_without_historical_splicing')
    l,b,m,pairs=fixture(warm=True);counts=initial_counts();session=ShadowSession(l)
    observer=GuardRecorder(MemorySink());observer.external_phase('preparation',counts)
    origin=FastIssuedOrigin(session,b,m,pairs,counts,generation=0,source_kind='synthetic')
    target,evidence,plan=select_original(origin,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True)
    assert target['search_calls']==1 and target['entry_errors']>0 and target['target']==plan['joint_correction']['target']
    assert evidence['table_hash']==evidence['plan']['selection']['table_hash']
    names.append('one_original_selection_complete_table_bound')
    try:select_original(origin,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True)
    except ValueError as exc:assert 'already performed' in str(exc)
    else:raise AssertionError('duplicate original scan permitted')
    names.append('second_original_target_search_rejected')
    observer.external_phase('solver',counts);frame=observer.begin('solver')
    # Use the same public API as real cells, with the synthetic permission explicit.
    from ..mainline_continuous_issued_adapter_v1 import adapter
    original_api=adapter.solve_and_advance
    def synthetic_api(*a,**k):return original_api(*a,**k,synthetic_only=True)
    from . import runtime
    with patch.object(runtime,'solve_and_advance',synthetic_api):
        step,record=public_step(origin,target['target'],PREP/'native_step1','B5_seed123_cp0',observer,monotonic()+180)
        assert record['adopted'] and read(PREP/'native_step1/issuance_check.json')['repacked_proof_rejected']
        names.append('real_public_API_native_solve_and_pre_adoption_repacked_proof_rejection')
        successor=FastIssuedOrigin(session,b,m,pairs,counts,generation=1,source_kind='synthetic')
        try:select_original(successor,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True)
        except ValueError as exc:assert 'generation zero' in str(exc)
        else:raise AssertionError('successor reselected target')
        names.append('target_reselection_after_adoption_rejected')
        step2,record2=public_step(successor,target['target'],PREP/'native_step2','B5_seed123_cp0',observer,monotonic()+180)
        assert record2['adopted'] and record2['shared_iteration_cost']>record['shared_iteration_cost']
        assert counts['target_selection_derivative_passes']==1
        names.append('second_current_native_step_fixed_target_shared_cost')
    observer.end(frame);observer.external_phase('complete',counts)
    reader=StatusReader(PREP/'unused')
    for n,s in enumerate(observer.sink.states,1):reader.accept(dict(state_sequence=n,state=s))
    assert reader.closed_solver;session.validate_live();names.append('one_continuous_clock_and_actual_learner_unchanged')
    return dict(passed=True,checks=len(names),names=names,synthetic_counts=counts,research_executed=False)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one prospective full18 preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        result=controls();write_at(PREP,'checks.json',result);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='FULL18_CONTINUOUS_PREFLIGHT_PASSED',checks=result['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
