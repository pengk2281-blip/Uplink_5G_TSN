import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
from .common import *


def require_authorization(text):
    if not isinstance(text,str) or not text.strip():
        raise PermissionError('execution requires recorded direct user instruction; preflight does not supply it')


def output_size():
    total=0
    for p in RUN.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass  # Atomic status replacement may remove the temporary name.
    return total


def bounded(argv,seconds,name,cell=None):
    c=settings();begin=monotonic();peak=0;reason=None;last=None
    stdout=RUN/'logs'/f'{name}.out.log';stderr=RUN/'logs'/f'{name}.err.log';stdout.parent.mkdir(parents=True,exist_ok=True)
    with stdout.open('xb') as out,stderr.open('xb') as err:
        options=dict(cwd=str(ROOT),stdout=out,stderr=err)
        if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
        process=subprocess.Popen(argv,**options)
        try:
            while process.poll() is None:
                now=monotonic()
                if now-begin>=seconds:reason='HARD_PHASE_TIME_LIMIT'
                try:
                    current=working_set(process.pid);peak=max(peak,current)
                    if current>c['worker_memory_bytes']:reason='WORKING_SET_LIMIT'
                except OSError:
                    if process.poll() is None:reason='RESOURCE_MONITOR_ERROR'
                if output_size()>c['output_bytes']:reason='OUTPUT_LIMIT'
                if cell:
                    path=RUN/'phases'/f'{cell}.json'
                    if path.exists():
                        try:last=read(path)
                        except PermissionError:pass  # A transient Windows sharing lock retains the last snapshot.
                        except ValueError:reason='STATUS_INTEGRITY_ERROR'
                        if last and last['solver_active'] and now-last['solver_since']>=c['solver_seconds']:
                            reason='HARD_SOLVER_TIME_LIMIT'
                if reason:process.kill();process.wait(timeout=5);break
                sleep(.1)
        except BaseException:
            if process.poll() is None:process.kill();process.wait(timeout=5)
            raise
        code=process.wait(timeout=5)
    return dict(exit_code=code,stop_reason=reason,seconds=monotonic()-begin,budget_seconds=seconds,
                sampled_peak_working_set_bytes=peak,sampling_seconds=.1,last_phase=last,
                stdout=stdout.relative_to(ROOT).as_posix(),stderr=stderr.relative_to(ROOT).as_posix(),process_scope='owned child PID only')


def execute(user_authorization):
    require_authorization(user_authorization)
    if RUN.exists():raise FileExistsError('one separately registered attempt; no retry or overwrite')
    begin=monotonic()
    design=read(DESIGN/'delivery_manifest.json');verify(design['bindings'],design['external'])
    assert read(DESIGN/'decision.json')['real_solver_calls']==0
    c=settings()
    bindings={**design['bindings'],(DESIGN/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(DESIGN/'delivery_manifest.json')}
    write_at(RUN,'entry.json',dict(bindings=bindings,external=design['external'],direct_user_authorization=user_authorization,
                                 frozen_design_hash=sha(DESIGN/'delivery_manifest.json'),scientific_settings=c,
                                 separate_attempt=True,old_attempt_resumed=False,training_permission=False))
    completed=[];stop=None
    for cell in cells():
        remaining=c['execution_seconds_including_preparation']-(monotonic()-begin)
        if remaining<=0:stop='TOTAL_EXECUTION_TIME_LIMIT';break
        result=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_behavior_repair_timed_trial_v1.runtime',cell],
                       min(c['cell_seconds'],remaining),cell,cell)
        write_at(RUN,'supervision/'+cell+'.json',result)
        if result['exit_code'] or result['stop_reason']:stop=result['stop_reason'] or 'WORKER_ERROR';break
        completed.append(cell)
    verify(bindings,design['external'])
    if monotonic()-begin>=c['execution_seconds_including_preparation']:stop='TOTAL_EXECUTION_TIME_LIMIT'
    write_at(RUN,'execution.json',dict(completed=completed,expected_cells=cells(),complete=len(completed)==18,
                                     stop_reason=stop,seconds=monotonic()-begin,attempts=1,retries=0,training_permission=False))
    print(dict(completed=len(completed),stop_reason=stop,real_trial_closed=True),flush=True)


def review():
    assert (RUN/'execution.json').exists() and not (RUN/'review_supervision.json').exists()
    result=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_behavior_repair_timed_trial_v1.runtime','review'],settings()['review_seconds'],'review')
    write_at(RUN,'review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('finite independent review stopped')
    print(dict(review_closed=True,supervision=result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','execute','review']);p.add_argument('--user-authorization')
    a=p.parse_args()
    if a.mode=='preflight':
        from .checks import checked_main
        checked_main()
    elif a.mode=='execute':execute(a.user_authorization)
    else:review()
