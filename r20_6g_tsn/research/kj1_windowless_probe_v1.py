"""One metered, no-business console-isolation/cooperative-stop validation."""
import time
ENTER=time.perf_counter()
import ctypes
import json
import os
from pathlib import Path
import sys
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/kj1_windowless_probe_v1_20261031'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_evaluation_recovery_v1_20261031'
MODULE='r20_6g_tsn.research.kj1_windowless_probe_v1'


def witness(role):
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetConsoleWindow.restype=ctypes.c_void_p
    window=k.GetConsoleWindow()
    ids=(ctypes.c_uint32*8)()
    ctypes.set_last_error(0)
    count=k.GetConsoleProcessList(ids,8);own_error=ctypes.get_last_error()
    ctypes.set_last_error(0)
    attached=k.AttachConsole(os.getppid());parent_error=ctypes.get_last_error()
    if attached:k.FreeConsole()
    value=dict(pid=os.getpid(),parent_pid=os.getppid(),executable=sys.executable,
        console_window=window or 0,console_process_count=count,own_console_error=own_error,
        parent_console_attached=bool(attached),parent_console_error=parent_error)
    atomic(OUT/(role+'_console.json'),value)
    assert Path(sys.executable).name.lower()=='pythonw.exe'
    assert not window and count==0 and own_error==6
    assert not attached and parent_error==6
    return value


def prepare():
    if (OUT/'protocol.json').exists():raise FileExistsError('one infrastructure attempt')
    prior=read(PREV/'review.json')['cost']
    files=[Path(__file__),OUT/'PLAN.md',ROOT/'goals.md',PREV/'review.json',
        ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py',
        ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py',
        ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py',
        ROOT/'r20_6g_tsn/tools/start_persistent_python_task.ps1',
        ROOT/'r20_6g_tsn/tools/start_windowless_python_task.ps1']
    p=dict(authorization='User approved proposed windowless launch repair and no-business validation only',
        wall_cap_seconds=60,attempts=1,inputs={str(f):sha(f) for f in files},inherited=prior,
        no_business=True,no_training=True,no_automatic_research_restart=True,
        interpreter='C:/Users/KPP/miniconda3/envs/myenv/pythonw.exe',
        interpreter_sha256=sha(Path('C:/Users/KPP/miniconda3/envs/myenv/pythonw.exe')))
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker'],workload='NO_BUSINESS_WINDOWLESS_VALIDATION',
        wall_cap_seconds=60,cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
        inherited_lower=prior['cumulative_charge_lower_seconds'],
        inherited_occupancy=prior['cumulative_conservative_occupancy_seconds'],
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=ENTER,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def supervise():
    p=read(OUT/'protocol.json')
    for f,h in p['inputs'].items():assert sha(Path(f))==h,f
    assert sha(Path(sys.executable))==p['interpreter_sha256']
    witness('supervisor')
    from r20_6g_tsn.research.kj1_durable_meter_v5 import supervise as run
    return run(OUT)


def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    witness('worker')
    journal=AppendProgress(OUT/'progress.jsonl');start=time.perf_counter();n=0
    while True:
        n+=1
        journal.publish(dict(phase='NO_BUSINESS',optimizer_updates=0,heartbeat=n,pid=os.getpid(),elapsed=time.perf_counter()-start))
        if (OUT/'STOP_REQUEST.json').exists():
            atomic(OUT/'results.json',dict(complete=True,status='COOPERATIVE_STOP',optimizer_updates=0,
                business_endpoint_accesses=0,heartbeat=n,environment_constructed=False))
            journal.close();return 0
        if time.perf_counter()-start>=35:
            atomic(OUT/'results.json',dict(complete=False,status='NO_COOPERATIVE_REQUEST_WITHIN_PROBE',optimizer_updates=0))
            journal.close();return 1
        time.sleep(.25)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='supervise':sys.exit(supervise())
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise ValueError('unknown command')
