import copy
import json
import os
import sys
import threading
from time import monotonic
from unittest.mock import patch
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_behavior_repair_timed_trial_v1.event_review import parse_events
from .common import *
from .transport import AppendOnlySink,StatusReader
from .fixtures import Clock,prepare,finish,bare_state
from .supervision import bounded,reason


def forbidden(*a,**k):raise AssertionError('replace, rename, truncate or research execution forbidden')


def bad(fn):
    try:fn()
    except (ValueError,OSError,TypeError,KeyError):return
    raise AssertionError('invalid record accepted')


def encoded(sequence,state):return (json.dumps(dict(state_sequence=sequence,state=state),separators=(',',':'))+'\n').encode()


def parser_checks(names):
    directory=OUT/'reader_controls';directory.mkdir()
    def control(label,raw):
        path=directory/f'{label}.jsonl';path.write_bytes(raw);return path,StatusReader(path)
    active=bare_state(True,100.,5,1,'solver');inactive=bare_state(False,100.,6,2,'certificate')
    a=encoded(1,active);b=encoded(2,inactive)
    path,r=control('partial_inactive',a+b[:-1]);assert r.poll()==active and r.tail and r.expired(220.,120)
    assert not r.expired(219.999,120);names.extend(['partial_inactive_does_not_cancel_clock','original_120_second_boundary'])
    with path.open('ab') as out:out.write(b[-1:])
    assert r.poll()==inactive and not r.active
    bad(lambda:r.finish(True))  # Certificate phase is not a completed worker.
    with path.open('ab') as out:out.write(encoded(3,{**inactive,'phase':'complete','last_sequence':3}))
    assert r.finish(True)['partial_tail_bytes']==0
    names.extend(['partial_tail_completed_once_without_retry','certificate_phase_not_worker_completion'])
    raw=encoded(1,bare_state());path,r=control('partial_first',raw[:-1]);assert r.poll() is None
    with path.open('ab') as out:out.write(b'\n')
    assert r.poll()==bare_state();names.append('partial_first_record_not_published')
    for label,raw in [
        ('bad_json',a+b'{invalid}\n'),('sequence_gap',a+encoded(3,inactive)),
        ('counter_decrease',a+encoded(2,{**inactive,'counts':dict(synthetic_calls=4)})),
        ('origin_changed',a+encoded(2,{**active,'solver_since':101.,'last_sequence':2})),
        ('restart',a+b+encoded(3,{**active,'counts':dict(synthetic_calls=7),'last_sequence':3})),
        ('incomplete_cancel',a+encoded(2,{**active,'solver_active':False,'last_sequence':2})),
        ('event_gap',a+encoded(2,{**inactive,'last_sequence':4})),
        ('bool_counter',a+encoded(2,{**inactive,'counts':dict(synthetic_calls=True)})),
        ('frame_drop',encoded(1,{**active,'stack':[dict(id=1,stage='solver',since=100.),dict(id=2,stage='slsqp_backend',since=100.)]})+encoded(2,inactive)),
        ('empty_complete',b'\n'),('tail_bound',b'x'*65536)]:
        path,r=control(label,raw);bad(r.poll);names.append('reject_'+label)
    path,r=control('truncated',a);r.poll();path.write_bytes(b'');bad(r.poll);names.append('reject_journal_truncation')
    missing=StatusReader(directory/'absent.jsonl');assert missing.poll() is None;bad(lambda:missing.finish(True))
    names.append('missing_initial_file_not_completion')


def sink_failures(names):
    s=AppendOnlySink('synthetic',OUT/'sink_short_write');real=s.events
    class Short:
        def write(self,raw):real.write(raw[:5]);return 5
        def flush(self):real.flush()
        def close(self):real.close()
    s.events=Short();bad(lambda:s.event(dict(sequence=1)));assert s.failed
    bad(lambda:s.state(bare_state()));assert s.state_sequence==0;s.close()
    names.extend(['short_write_stops_without_retry','failed_sink_cannot_continue'])
    s=AppendOnlySink('synthetic',OUT/'sink_large_record');bad(lambda:s.event(dict(x='x'*65536)))
    assert s.failed and s.log.stat().st_size==0;s.close();names.append('oversize_rejected_before_write')
    directory=OUT/'sink_reuse';s=AppendOnlySink('synthetic',directory);s.state(bare_state());s.close()
    before=sha(s.status);bad(lambda:AppendOnlySink('synthetic',directory));assert sha(s.status)==before
    names.append('old_log_directory_reuse_rejected_without_change')


def main():
    start=monotonic();cfg,entry=enter();end=start+cfg['implementation_seconds'];names=[]
    sink=AppendOnlySink('synthetic',OUT/'concurrent');clock=Clock();r,counts,parent,backend=prepare(sink,clock)
    reader=StatusReader(sink.status);assert reader.poll()['stack'][-1]['stage']=='slsqp_backend'
    prefix=sink.status.read_bytes();records=[];errors=[];ready=threading.Event();changed=threading.Event();done=threading.Event()
    def concurrent_reader():
        try:
            # Ordinary Python read handle remains open through all 200 writer append operations.
            with sink.status.open('rb') as held:
                assert held.read()==prefix
                for generation in range(1,cfg['synthetic_concurrent_generations']+1):
                    deadline(end);ready.set();assert changed.wait(5);changed.clear();state=reader.poll()
                    assert state['counts']['synthetic_calls']==generation and state['solver_since']==100.
                    assert reader.state_sequence==generation+5 and state['last_sequence']==generation+4 and not reader.tail
                    records.append(dict(generation=generation,state_sequence=reader.state_sequence,
                        event_sequence=state['last_sequence'],count=state['counts']['synthetic_calls']))
                    done.set()
        except BaseException as error:errors.append(dict(type=type(error).__name__,message=str(error)));ready.set();done.set()
    thread=threading.Thread(target=concurrent_reader,daemon=True);thread.start()
    try:
        with patch.object(Path,'replace',forbidden),patch.object(Path,'rename',forbidden),patch.object(os,'replace',forbidden):
            for generation in range(1,cfg['synthetic_concurrent_generations']+1):
                deadline(end);assert ready.wait(5);ready.clear()
                if errors:raise AssertionError(errors)
                clock.value+=.01;counts['synthetic_calls']=generation;r.event('phase',phase='solver')
                changed.set();assert done.wait(5);done.clear()
                if errors:raise AssertionError(errors)
            thread.join(5);assert not thread.is_alive() and not errors
            finish(r,parent,backend,clock)
        assert sink.status.read_bytes().startswith(prefix) and len(records)==200
    finally:sink.close()
    names.extend(['ordinary_read_handle_held_during_200_appends','all_generations_bound_to_events_and_counts',
                  'original_prefix_unchanged','no_replace_or_rename_calls','duplicate_linked_event_status_supported'])
    final_status=reader.finish(True);assert final_status['records']==208
    memory=MemorySink();reference_clock=Clock();rr,cc,pp,bb=prepare(memory,reference_clock)
    for generation in range(1,201):
        reference_clock.value+=.01;cc['synthetic_calls']=generation;rr.event('phase',phase='solver')
    finish(rr,pp,bb,reference_clock)
    events=[json.loads(line) for line in sink.log.read_text(encoding='utf-8').splitlines()]
    envelopes=[json.loads(line) for line in sink.status.read_text(encoding='utf-8').splitlines()]
    assert events==memory.events and [v['state'] for v in envelopes]==memory.states and r.summary()==rr.summary()
    parse_events(sink.log.read_text(encoding='utf-8'),True,r.summary())
    names.extend(['original_Recorder_event_payloads_identical','original_Recorder_all_status_payloads_identical',
                  'original_nested_event_review_passed','normal_final_status_complete'])
    parser_checks(names);sink_failures(names);deadline(end)
    # Actual process checks use the production interface supervisor and original fixed budgets.
    outcomes={};original=scientific()
    for mode in ['normal','error','corrupt','blocked']:
        deadline(end);directory=OUT/'child_controls'/mode
        result=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_behavior_repair_append_log_v1.synthetic_child',mode,str(directory)],
            directory,mode,original['cell_seconds'],'synthetic')
        outcomes[mode]=result;write('child_'+mode+'.json',result)
        if mode=='normal':assert result['exit_code']==0 and not result['stop_reason'] and result['journal']['normal_return']
        elif mode=='error':assert result['exit_code']!=0 and not result['stop_reason'] and result['journal']['normal_return'] is False
        elif mode=='corrupt':assert result['stop_reason']=='STATUS_INTEGRITY_ERROR' and result['exit_code']!=0
        else:
            assert result['stop_reason']=='HARD_SOLVER_TIME_LIMIT' and result['exit_code']!=0
            j=result['journal'];assert j['partial_tail_bytes']>0 and j['last_state']['stack'][-1]['stage']=='slsqp_backend'
            assert result['solver_seconds']==original['solver_seconds']==120
            assert result['previous_solver_check_at']<j['solver_since']+120<=result['stop_observed_at']
        names.append('actual_synthetic_child_'+mode+'_outcome')
    names.extend(['actual_120_second_stop_on_first_expired_observation','partial_inactive_tail_preserves_original_timer','blocked_backend_retained_after_owned_child_stop'])
    assert reason(300,0,300,0,0,None,original)=='HARD_PHASE_TIME_LIMIT'
    assert reason(1,0,300,original['worker_memory_bytes']+1,0,None,original)=='WORKING_SET_LIMIT'
    assert reason(1,0,300,0,original['output_bytes']+1,None,original)=='OUTPUT_LIMIT'
    names.extend(['original_cell_budget_branch','original_memory_budget_branch','original_output_budget_branch'])
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(names),check_names=names,concurrent_records=records,
        normal_status=final_status,original_Recorder_preserved=True,events=len(events),states=len(envelopes),
        actual_synthetic_child_processes=4,real_clock_watchdog_tests=1,
        watchdog_solver_elapsed=outcomes['blocked']['stop_observed_at']-outcomes['blocked']['journal']['solver_since'],
        research_solver_calls=0,research_checkpoint_reads=0,research_network_calls=0,research_updates=0,
        old_sources_unchanged=True,scientific_settings_unchanged=True,seconds=monotonic()-start)
    write('implementation_checks.json',result)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(passed=True,checks=len(names),generations=200,watchdog_elapsed=result['watchdog_solver_elapsed'],seconds=result['seconds']),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('implementation_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),research_solver_calls=0))
        raise
