from pathlib import Path
from time import monotonic,sleep
import subprocess,sys
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set

OUT=BASE/'artifacts/g8_nonzero_online_window_v1'
PARENT=BASE/'artifacts/g8_nonzero_initial_source_v1'
PROTO=BASE/'docs/G8_NONZERO_ONLINE_WINDOW_V1_PROTOCOL.md'

def main():
    if OUT.exists():raise FileExistsError('one frozen full table online window')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],registered_batches=2,shared_iterations=200,max_parameters=1000,max_complete_J=1000,max_scalar_calls=1000,max_attempts=16,automatic_retries=0,G8_original=False)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);begin=monotonic();peak=0;reason=None
    try:
        with (OUT/'worker.out').open('w',encoding='utf-8') as stdout,(OUT/'worker.err').open('w',encoding='utf-8') as stderr:
            proc=subprocess.Popen([sys.executable,'-u','-m','r20_6g_tsn.research.g8_nonzero_online_window_v1.runtime'],cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            write_at(OUT,'owned_worker.json',dict(pid=proc.pid,started=monotonic()))
            while proc.poll() is None:
                now=monotonic()
                try:peak=max(peak,working_set(proc.pid))
                except OSError:
                    if proc.poll() is None:reason='MEMORY_MONITOR_ERROR'
                if peak>3221225472:reason='WORKING_SET_LIMIT'
                elif now-begin>=7500:reason='HARD_WORKER_TIME_LIMIT'
                elif sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>128*1024**2:reason='OUTPUT_LIMIT'
                clock=OUT/'shared_solver_clock.json'
                if clock.exists():
                    try:since=read(clock)['since']
                    except (ValueError,PermissionError):since=None
                    if since is not None and now-since>=7200:reason='SHARED_SOLVER_TIME_LIMIT'
                if reason:proc.terminate();proc.wait();break
                sleep(.1)
            code=proc.wait()
        write_at(OUT,'supervision.json',dict(exit_code=code,stop_reason=reason,peak_working_set=peak,seconds=monotonic()-begin,owned_pid=proc.pid,owned_exited=True))
        result=read(OUT/'result.json') if (OUT/'result.json').exists() else None
        write_at(OUT,'decision.json',dict(passed=bool(not reason and code==0 and result is not None and result['window_success']),status='WINDOW_COMPLETED_PENDING_INDEPENDENT_REVIEW' if not reason and code==0 else 'WORKER_STOPPED',result=result,G8_original=False))
        verify(entry['bindings'],entry['external']);print(dict(exit_code=code,reason=reason,result=result),flush=True)
    except BaseException as exc:write_at(OUT,'pipeline_failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
