import argparse,json,os,subprocess,sys
from time import monotonic,sleep
from .common import *
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set

def main():
    if (OUT/'supervision.json').exists() or (OUT/'execution.json').exists():raise FileExistsError('no repeat diagnostic')
    cfg=read(PLAN);begin=monotonic();reason=None;peak=0
    with (OUT/'worker.out').open('xb') as so,(OUT/'worker.err').open('xb') as se:
        proc=subprocess.Popen([sys.executable,'-m','r20_6g_tsn.research.mainline_native_internal_audit_v1.worker'],
            cwd=ROOT,stdout=so,stderr=se,creationflags=subprocess.CREATE_NO_WINDOW)
        while proc.poll() is None:
            t=monotonic();peak=max(peak,working_set(proc.pid))
            if t-begin>=cfg['execution_seconds']:reason='EXECUTION_TIME_LIMIT'
            if peak>cfg['worker_memory_bytes']:reason='MEMORY_LIMIT'
            p=OUT/'active_call.json'
            if p.exists():
                try:v=json.loads(p.read_text(encoding='utf-8'))
                except (ValueError,PermissionError):v={}
                if v.get('since') is not None and t-v['since']>=cfg['native_call_seconds']:reason='NATIVE_CALL_TIME_LIMIT'
            if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['output_bytes']:reason='OUTPUT_LIMIT'
            if reason:proc.terminate();proc.wait();break
            sleep(.1)
    write_at(OUT,'supervision.json',dict(exit_code=proc.returncode,stop_reason=reason,seconds=monotonic()-begin,
        peak_working_set_bytes=peak,owned_process_only=True,automatic_retries=0))
    if proc.returncode or reason:raise RuntimeError('data-free diagnostic stopped')
    print(dict(completed=True,peak_MiB=peak/2**20),flush=True)

if __name__=='__main__':main()
