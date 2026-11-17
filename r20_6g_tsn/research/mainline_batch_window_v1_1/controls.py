from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_batch_window_v1 import controls as original
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink,Recorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader
from ..mainline_continuous_full18_v1_1.counts import initial_counts

def clock_checks():
    names=[];sink=MemorySink();r=Recorder(sink);c=initial_counts();r.external_phase('preparation',c)
    r.external_phase('solver',c);frame=r.begin('solver');start=r.solver_since
    r.call('slsqp_backend',lambda:None);r.call('batch_certificate',lambda:None)
    r.call('next_batch_capture',lambda:None);r.call('slsqp_backend',lambda:None)
    assert all(s['solver_since']==start and s['solver_active'] for s in sink.states[2:])
    names.append('one_continuous_clock_across_two_native_calls_and_batch_transition')
    reader=StatusReader(PREP/'unused')
    for n,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=n,state=s))
    assert reader.expired(start+settings()['solver_seconds'],settings()['solver_seconds'])
    names.append('shared_timeout_remains_effective_during_between_batch_certification')
    r.end(frame);r.external_phase('certificate',c);r.external_phase('complete',c)
    reader=StatusReader(PREP/'unused')
    for n,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=n,state=s))
    assert reader.closed_solver and not reader.active and reader.last['phase']=='complete'
    names.append('original_no_restart_reader_accepts_complete_window')
    bad=MemorySink();r=Recorder(bad);r.external_phase('preparation',c);r.external_phase('solver',c)
    f=r.begin('solver');r.end(f);r.external_phase('certificate',c);r.external_phase('solver',c)
    reader=StatusReader(PREP/'unused')
    try:
        for n,s in enumerate(bad.states,1):reader.accept(dict(state_sequence=n,state=s))
    except ValueError as exc:assert 'clock reset' in str(exc) or 'solver restart' in str(exc)
    else:raise AssertionError('old per-batch timer restart accepted')
    names.append('old_batch_local_clock_reset_counterexample_rejected')
    source=read(OLD/'supervision/B4_seed42_cp3.json')
    assert source['owned_process_exited'] and source['stop_reason'] is None
    names.append('intentional_old_abort_not_misclassified_as_timeout')
    return names

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one continuous-clock repair preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        with patch.object(original,'PREP',PREP),patch.object(original,'OUT',OUT):result=original.controls()
        result['names']+=clock_checks();result['checks']=len(result['names']);result['continuous_window_clock']=True
        write_at(PREP,'checks.json',result);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='BATCH_WINDOW_CONTINUOUS_CLOCK_PREFLIGHT_PASSED',checks=result['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc)));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
