from time import monotonic
from copy import deepcopy
from unittest.mock import patch
from .common import *
from .target import select,SelectionCounts
from ..mainline_batch_window_v1 import controls as original
from ..mainline_batch_window_v1_1 import controls as clock
from ..mainline_batch_window_v1.window import BatchWindow,BatchOrigin
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_continuous_full18_v1_1.counts import initial_counts
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader

def accounting_checks():
    c=initial_counts();l,b,m,pairs=fixture(warm=True);sink=MemorySink();observer=GuardRecorder(sink)
    observer.external_phase('preparation',c);tables=[]
    for index in (0,1):
        window=BatchWindow(l);window.open_batch(b)
        scope=deepcopy(m)
        if index==1:scope[1]['guidance']=['0','1']
        origin=BatchOrigin(window,b,scope,pairs,c,generation=0,source_kind='synthetic')
        goal,evidence,_=observer.call('target_selection',select,origin,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True)
        assert c['target_selection_derivative_passes']==index+1
        assert observer.counts is c
        assert sink.states[-1]['counts']==dict(c)
        tables.append(evidence['counts']['target_selection_analytic_actions'])
        assert evidence['counts']['target_selection_derivative_passes']==1
        window.abort('independent synthetic scanner fixture complete')
    assert tables[1]<tables[0] and c['target_selection_analytic_actions']==sum(tables)>0
    observer.external_phase('complete',c);reader=StatusReader(PREP/'unused')
    for n,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=n,state=s))
    write_at(PREP,'two_selection_accounting.json',dict(counts=c,local_action_counts=tables,
        original_status_reader_passed=True,independent_synthetic_scanners=True,new_solver_calls=0))
    names=['two_actual_target_scans_accumulate_shared_passes_and_action_counts','original_status_reader_accepts_repeated_scanner_counts']
    shared=initial_counts();a=SelectionCounts(shared);a['target_selection_derivative_passes']=1;a['target_selection_analytic_actions']=8
    b=SelectionCounts(shared);b['target_selection_derivative_passes']=1;b['target_selection_analytic_actions']=4
    assert shared['target_selection_derivative_passes']==2 and shared['target_selection_analytic_actions']==12
    names.append('smaller_second_action_scan_does_not_decrease_global_counter')
    names+=['observer_stays_attached_to_global_counters','smaller_second_actual_scanner_passes_original_status_reader','last_scanner_event_reports_current_global_counters']
    return names

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one monotonic-accounting repair preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        with patch.object(original,'PREP',PREP),patch.object(original,'OUT',OUT),patch.object(original,'select',select):r=original.controls()
        with patch.object(clock,'PREP',PREP),patch.object(clock,'OLD',BASE/'artifacts/mainline_batch_window_v1'):r['names']+=clock.clock_checks()
        r['names']+=accounting_checks();r['checks']=len(r['names'])
        write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='BATCH_WINDOW_GLOBAL_TELEMETRY_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc)));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
