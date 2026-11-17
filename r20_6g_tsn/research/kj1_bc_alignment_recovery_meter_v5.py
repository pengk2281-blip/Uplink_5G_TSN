"""Windowless supervision for the single approved 1800-second bounded BC/menu package.

Uses the validated v5 progress reader, target-update interpretation, atomic
fee journal and native Windows memory probe. It adds explicit whole-package
accounting and a wall cutoff independent of the cooperative-stop grace.
No scientific imports, automatic retry, budget renewal or stage selection.

Required spec.json fields are documented by validate_spec. The driver freezes
prelaunch_new_seconds before creating this spec; inherited project charges
already include that amount. Child costs are not added again to parent wall.
"""
from pathlib import Path
import json
import math
import os
import subprocess
import traceback
import sys
import time

from r20_6g_tsn.research import kj1_durable_meter_v5 as V5
from r20_6g_tsn.research import kj1_progress_journal_v1 as progress_journal

ROOT=Path(__file__).resolve().parents[2]
TARGET='r20_6g_tsn.research.kj1_bc_alignment_recovery_v5'
read,atomic,sha=V5.read,V5.atomic,V5.sha


def validate_spec(folder, spec=None, *, require_windowless=False):
    """Validate already frozen inputs, without starting a process or timer."""
    folder=Path(folder).resolve()
    p=read(folder/'spec.json') if spec is None else spec
    if sha(folder/'spec.json')!=read(folder/'binding.json')['spec_sha256']:
        raise ValueError('bounded BC/menu meter spec binding mismatch')
    required=('module','args','whole_new_cap_seconds','prelaunch_new_seconds',
        'wall_cap_seconds','billing_entry_perf','billing_entry_utc_ns',
        'inherited_lower','inherited_occupancy','inherited_evidence',
        'inherited_evidence_sha256','source_sha256','parent_meter_source_sha256',
        'progress_journal_source_sha256','cooperative_grace_seconds',
        'journal_interval_seconds','aggregate_RSS_bytes')
    if any(key not in p for key in required):
        raise ValueError('bounded BC/menu meter has unbound required fields')
    if p['module']!=TARGET or p['args']!=['worker']:
        raise ValueError('bounded BC/menu meter cannot dispatch another workload')
    if p['whole_new_cap_seconds']!=1800:
        raise ValueError('approved whole package cap changed')
    for key in ('prelaunch_new_seconds','wall_cap_seconds','billing_entry_perf',
                'inherited_lower','inherited_occupancy'):
        if isinstance(p[key],bool) or not isinstance(p[key],(int,float)) or not math.isfinite(p[key]) or p[key]<0:
            raise ValueError('invalid finite cost field '+key)
    if not 180<p['wall_cap_seconds']<=1800-p['prelaunch_new_seconds']+1e-9:
        raise ValueError('remaining wall exceeds whole package or lacks closeout')
    if p['cooperative_grace_seconds']!=180 or p['journal_interval_seconds']!=1:
        raise ValueError('bound closeout or fee interval changed')
    if p['aggregate_RSS_bytes']!=2*1024**3:
        raise ValueError('bound aggregate RSS cap changed')
    for path,digest in ((Path(__file__),p['source_sha256']),
        (Path(V5.__file__),p['parent_meter_source_sha256']),
        (Path(progress_journal.__file__),p['progress_journal_source_sha256']),
        (Path(p['inherited_evidence']),p['inherited_evidence_sha256'])):
        if sha(path)!=digest:raise ValueError('changed meter binding '+str(path))
    if require_windowless and Path(sys.executable).name.lower()!='pythonw.exe':
        raise ValueError('persistent bounded supervisor requires verified pythonw.exe')
    return p


def process_alive(pid):
    """Read-only Windows process status; inaccessible processes fail closed."""
    import ctypes
    from ctypes import wintypes
    if type(pid) is not int or pid<=0:raise ValueError('invalid PID evidence')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    kernel.GetExitCodeProcess.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD))
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        if ctypes.get_last_error()==87:return False
        raise OSError(ctypes.get_last_error(),'cannot establish process exclusion')
    try:
        code=wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):
            raise OSError(ctypes.get_last_error(),'cannot read process status')
        return code.value==259
    finally:kernel.CloseHandle(handle)


def supervise(folder,*,resume=False):
    folder=Path(folder).resolve();p=validate_spec(folder,require_windowless=True)
    if resume:raise ValueError('This finite package permits no resume or automatic retry')
    journal=folder
    if (folder/'STOP_REQUEST.json').exists() or (folder/'results.json').exists():
        raise ValueError('A stopped or completed package cannot be launched again')
    with (journal/'attempt_started.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(),spec_sha256=sha(folder/'spec.json')),stream)
    start=p['billing_entry_perf'];deadline=start+p['wall_cap_seconds']
    # The final three seconds belong to forced termination/final billing,
    # never to new actions. A late STOP cannot extend this hard deadline.
    force_cutoff=deadline-3
    child=None;requested=None;reason='NORMAL';sequence=0;peak=0
    target_exited=False;memory=None;reader=None;final=None

    def publish(is_final):
        nonlocal sequence,final
        sequence+=1;now=time.perf_counter();charged=now-start
        update=V5.target_updates(journal,is_final and target_exited,reader,
                                target_exited=target_exited)
        value=dict(sequence=sequence,final=is_final,
            state='FINAL' if is_final else ('STOP_REQUESTED' if requested is not None else 'RUNNING'),
            supervisor_pid=os.getpid(),target_pid=child.pid if child else None,
            target_return_code=child.poll() if child else None,reason=reason,
            sampled_perf=now,sampled_utc_ns=time.time_ns(),billing_entry_perf=start,
            phase_charged_seconds=charged,remaining_seconds=max(0,deadline-now),
            prelaunch_new_seconds=p['prelaunch_new_seconds'],
            whole_new_spent_seconds=p['prelaunch_new_seconds']+charged,
            whole_new_cap_seconds=1800,
            cumulative_charge_lower_seconds=p['inherited_lower']+charged,
            cumulative_conservative_occupancy_seconds=p['inherited_occupancy']+charged,
            inherited_final_charge_unknown=True,old_stops_and_unknown_tails_preserved=True,
            charge_exact_for_recorded_phase=is_final,
            accounting_endpoint='last monotonic sample before final journal fsync; no child or CPU double charge',
            unexpected_loss_interpretation='last complete fee journal is lower bound; missing tail unknown',
            aggregate_RSS_peak_bytes=peak,workload='BOUNDED_CAUSAL_ROOT_REPRESENTATION_ALIGNMENT',
            automatic_resume_authorized=False,
            same_original_deadline=True,
            scientific_budget_not_extended_by_scheduler=True,**update)
        with (journal/'fees.jsonl').open('a',encoding='utf-8',newline='\n') as log:
            log.write(json.dumps(value,ensure_ascii=False)+'\n');log.flush();os.fsync(log.fileno())
        atomic(journal/'fees_latest.json',value)
        if is_final:atomic(journal/'settlement.json',value);final=value

    def kill_tree():
        nonlocal target_exited
        if child and child.poll() is None:
            subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],
                capture_output=True,timeout=2,creationflags=subprocess.CREATE_NO_WINDOW)
        if child:
            child.wait(timeout=1);target_exited=True

    try:
        reader=progress_journal.Reader(journal/'progress.jsonl')
        from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
        memory=MemoryProbe();publish(False)
        if time.perf_counter()>=deadline-180:
            raise TimeoutError('launch delay consumed active budget')
        with (journal/'target_stdout.log').open('x',encoding='utf-8') as out,(journal/'target_stderr.log').open('x',encoding='utf-8') as err:
            target_args=p['args']
            child=subprocess.Popen([sys.executable,'-m',p['module'],*target_args],
                cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW,
                env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            publish(False);next_journal=time.perf_counter()+1
            while child.poll() is None:
                now=time.perf_counter()
                if now>=force_cutoff:
                    reason='WHOLE_WALL_LIMIT__FORCED_TREE_STOP';kill_tree();break
                try:peak=max(peak,memory.rss()+memory.rss(os.getppid())+memory.rss(child.pid))
                except OSError:
                    if child.poll() is not None:break
                    raise
                if requested is None:
                    if peak>p['aggregate_RSS_bytes']:reason='AGGREGATE_RSS_LIMIT'
                    elif (folder/'STOP_REQUEST.json').exists():reason='COOPERATIVE_REQUEST'
                    elif now>=deadline-180:reason='WALL_LIMIT_CLOSEOUT'
                    else:reason='NORMAL'
                    if reason!='NORMAL':
                        requested=now
                        if not (folder/'STOP_REQUEST.json').exists():
                            atomic(folder/'STOP_REQUEST.json',dict(reason=reason))
                        publish(False)
                if requested is not None and now-requested>=180:
                    reason+='__FORCED_TREE_STOP';kill_tree();break
                if now>=next_journal:
                    publish(False);next_journal=now+1
                time.sleep(.1)
            child.wait(timeout=1);target_exited=True
            if child.returncode and reason=='NORMAL':reason='TARGET_FAILED'
            elif reason=='NORMAL' and (folder/'STOP_REQUEST.json').exists():reason='COOPERATIVE_REQUEST'
    except BaseException as error:
        reason='SUPERVISOR_EXCEPTION:'+repr(error)
        (folder/'supervisor_exception.txt').write_text(traceback.format_exc(),encoding='utf-8')
        try:kill_tree()
        except BaseException as cleanup:reason+='__CLEANUP_ERROR:'+repr(cleanup)
    finally:
        try:
            kill_tree()
        except BaseException as error:reason+='__CLEANUP_ERROR:'+repr(error)
        try:publish(True)
        finally:
            if reader is not None:reader.close()
            if memory is not None:memory.close()
    return 0 if final and final['target_return_code']==0 and reason=='NORMAL' else 1


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='supervise':
        raise SystemExit('usage: pythonw -m '+__spec__.name+' supervise OUTPUT_FOLDER')
    raise SystemExit(supervise(sys.argv[2]))
