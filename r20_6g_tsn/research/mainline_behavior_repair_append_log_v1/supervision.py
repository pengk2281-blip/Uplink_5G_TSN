"""Same frozen resource/time limits, using the append-only status reader."""
import os
from pathlib import Path
import subprocess
from time import monotonic,sleep
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
from .common import ROOT,scientific
from .transport import StatusReader


def output_size(out):
    total=0
    for p in Path(out).rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total


def reason(now,begin,seconds,memory,size,reader,cfg):
    if reader and reader.expired(now,cfg['solver_seconds']):return 'HARD_SOLVER_TIME_LIMIT'
    if now-begin>=seconds:return 'HARD_PHASE_TIME_LIMIT'
    if memory>cfg['worker_memory_bytes']:return 'WORKING_SET_LIMIT'
    if size>cfg['output_bytes']:return 'OUTPUT_LIMIT'
    return None


def bounded(argv,out,name,seconds,cell=None):
    out=Path(out);cfg=scientific();begin=monotonic();now=begin;peak=0;stop=None;last=None
    previous_solver_check=None;last_poll=begin;largest_poll_interval=0.
    reader=StatusReader(out/'phases'/f'{cell}.jsonl') if cell else None
    stdout=out/'logs'/f'{name}.out.log';stderr=out/'logs'/f'{name}.err.log';stdout.parent.mkdir(parents=True,exist_ok=True)
    with stdout.open('xb') as output,stderr.open('xb') as errors:
        options=dict(cwd=str(ROOT),stdout=output,stderr=errors)
        if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
        process=subprocess.Popen(argv,**options)
        try:
            while process.poll() is None:
                now=monotonic()
                largest_poll_interval=max(largest_poll_interval,now-last_poll);last_poll=now
                try:current=working_set(process.pid)
                except OSError:
                    if process.poll() is None:stop='RESOURCE_MONITOR_ERROR';break
                    current=0
                peak=max(peak,current)
                if reader:
                    try:last=reader.poll()
                    except (OSError,ValueError,TypeError,KeyError):last=reader.last;stop='STATUS_INTEGRITY_ERROR';break
                stop=reason(now,begin,seconds,current,output_size(out),reader,cfg)
                if stop:break
                if reader and reader.active:previous_solver_check=now
                sleep(.1)
            if stop and process.poll() is None:process.kill()
            code=process.wait(timeout=5)
            if reader:
                try:journal=reader.finish(normal=code==0 and stop is None);last=reader.last
                except (OSError,ValueError,TypeError,KeyError):
                    stop=stop or 'STATUS_INTEGRITY_ERROR';journal=None
            else:journal=None
        except BaseException:
            if process.poll() is None:process.kill();process.wait(timeout=5)
            raise
    return dict(exit_code=code,stop_reason=stop,seconds=monotonic()-begin,budget_seconds=seconds,
        sampled_peak_working_set_bytes=peak,sampling_seconds=.1,last_phase=last,journal=journal,
        stop_observed_at=now,solver_seconds=cfg['solver_seconds'],
        previous_solver_check_at=previous_solver_check,largest_observed_poll_interval=largest_poll_interval,
        process_scope='owned child PID only',stdout=stdout.relative_to(ROOT).as_posix(),stderr=stderr.relative_to(ROOT).as_posix())
