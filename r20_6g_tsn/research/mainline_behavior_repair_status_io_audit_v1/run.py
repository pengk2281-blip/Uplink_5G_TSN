import json
import threading
from time import monotonic
from ..mainline_behavior_repair_timed_trial_v1.telemetry import DiskSink
from .common import *
from .status_reader import opened,read_status


def state(generation):return dict(generation=generation,counts=dict(synthetic_calls=generation),synthetic_only=True)


def refused(fn):
    try:fn()
    except PermissionError as e:
        assert e.winerror==5;return dict(type=type(e).__name__,winerror=e.winerror)
    raise AssertionError('expected controlled no-delete-share conflict was not observed')


def main():
    start=monotonic();cfg,entry=enter();end=start+cfg['execution_seconds'];checks=[];evidence={}
    sink=DiskSink('synthetic',out=OUT/'synthetic_primary')
    try:
        sink.state(state(0));p=sink.status
        with p.open('rb') as ordinary:
            evidence['ordinary_reader']=refused(lambda:sink.state(state(1)))
            assert json.loads(ordinary.read())==state(0)
        assert read(p)==state(0);sink.state(state(1));assert read(p)==state(1)
        checks.extend(['ordinary_open_blocks_replace_same_WinError5','closed_reader_releases_conflict','failed_replace_preserves_old_snapshot'])
        with opened(p,share_delete=False) as restricted:
            evidence['explicit_no_delete_share']=refused(lambda:sink.state(state(2)))
            assert json.loads(restricted())==state(1)
        checks.append('native_no_delete_share_reproduces_same_conflict')
        with opened(p) as permissive:
            sink.state(state(2));assert json.loads(permissive())==state(1)
            assert read_status(p)==state(2)
        checks.extend(['delete_shared_read_handle_allows_original_writer_replace','open_old_handle_retains_complete_old_snapshot','new_path_has_complete_new_snapshot'])
        # A reader thread holds the native read-only handle during each original writer replacement.
        records=[];errors=[];ready=threading.Event();changed=threading.Event();read_done=threading.Event()
        def reader():
            try:
                for g in range(3,3+cfg['synthetic_concurrent_generations']):
                    deadline(end)
                    with opened(p) as contents:
                        ready.set();assert changed.wait(timeout=5);changed.clear()
                        old=json.loads(contents());new=read_status(p)
                        assert old==state(g-1) and new==state(g)
                        records.append(dict(generation=g,old_generation=old['generation'],new_generation=new['generation'],
                                            old_counter=old['counts']['synthetic_calls'],new_counter=new['counts']['synthetic_calls']))
                    read_done.set()
            except BaseException as error:
                errors.append(dict(type=type(error).__name__,message=str(error)));ready.set();read_done.set()
        thread=threading.Thread(target=reader,daemon=True);thread.start()
        for g in range(3,3+cfg['synthetic_concurrent_generations']):
            deadline(end);assert ready.wait(timeout=5);ready.clear()
            if errors:raise AssertionError(errors)
            sink.state(state(g));changed.set();assert read_done.wait(timeout=5);read_done.clear()
            if errors:raise AssertionError(errors)
        thread.join(timeout=5);assert not thread.is_alive() and not errors and len(records)==cfg['synthetic_concurrent_generations']
        checks.append('all_200_concurrent_old_and_new_snapshots_complete_and_bound')
        before=sha(p);assert read_status(p)==state(202) and sha(p)==before;checks.append('read_does_not_modify_bytes')
        try:read_status(p.with_name('absent.json'))
        except OSError:pass
        else:raise AssertionError('missing file error swallowed')
        checks.append('missing_file_error_propagates')
        malformed=OUT/'synthetic_primary'/'malformed.json';malformed.write_text('{',encoding='utf-8')
        try:read_status(malformed)
        except ValueError:pass
        else:raise AssertionError('malformed JSON silently accepted')
        checks.append('malformed_JSON_error_propagates')
    finally:sink.close()
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(checks),check_names=checks,controlled_conflicts=evidence,concurrent_records=records,
        concurrent_generations=len(records),real_incident_holder_identified=False,
        original_DiskSink_unchanged=True,candidate_reader_not_connected_to_frozen_runner=True,
        scientific_solver_calls=0,research_checkpoint_reads=0,research_network_calls=0,research_updates=0,
        ACL_modified=False,permission_escalation=False,scientific_trial_repeated=False,seconds=monotonic()-start)
    write('execution.json',result)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(passed=True,checks=len(checks),generations=len(records),scientific_solver_calls=0,seconds=result['seconds']),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('execution_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),scientific_solver_calls=0))
        raise
