import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
from .common import *


def bounded(module,seconds,name):
    cfg=read(CONFIG);start=monotonic();peak=0;reason=None;last=None
    out=OUT/'logs'/f'{name}.out.log';err=OUT/'logs'/f'{name}.err.log';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as stdout,err.open('xb') as stderr:
        options=dict(cwd=str(ROOT),stdout=stdout,stderr=stderr)
        if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
        process=subprocess.Popen([sys.executable,'-m',module],**options)
        while process.poll() is None:
            now=monotonic()
            if now-start>=seconds:reason='HARD_PHASE_TIME_LIMIT'
            try:
                current=working_set(process.pid);peak=max(peak,current)
                if current>cfg['worker_memory_bytes']:reason='WORKING_SET_LIMIT'
            except OSError:
                if process.poll() is None:reason='RESOURCE_MONITOR_ERROR'
            path=OUT/'phase.json'
            if path.exists():
                try:last=read(path)
                except (PermissionError,ValueError):last=None
                if last and last['phase'] in ('dense_values','stream_values','dense_jacobian','stream_jacobian') and now-last['since']>=cfg['method_seconds']:
                    reason='HARD_METHOD_TIME_LIMIT'
            if reason:process.kill();process.wait(timeout=5);break
            sleep(.1)
        code=process.wait(timeout=5)
    return dict(exit_code=code,stop_reason=reason,seconds=monotonic()-start,budget_seconds=seconds,
                sampled_peak_working_set_bytes=peak,sampling_seconds=.1,last_phase=last,
                process_scope='owned Popen child PID only',stdout=out.relative_to(ROOT).as_posix(),stderr=err.relative_to(ROOT).as_posix())


def main(mode):
    cfg=read(CONFIG);start=monotonic()
    if mode=='execute':
        if OUT.exists():raise FileExistsError('single read-only registered attempt; no overwrite/retry')
        p=ROOT/cfg['parent_manifest'];parent=read(p);verify(parent['bindings'],parent['external'])
        files=[CONFIG,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
        binding={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
        write('entry.json',dict(bindings=binding,external=parent['external'],parent_count=len(parent['bindings']),config=cfg,
                               one_fixed_original_point=True,solver_calls_allowed=0))
        result=bounded('r20_6g_tsn.research.mainline_behavior_repair_real_equivalence_v1.worker',
                       min(cfg['worker_seconds'],cfg['execution_seconds_including_preparation']-(monotonic()-start)),'execution')
        write('execution_supervision.json',result)
        verify(binding,parent['external'])
    else:
        prior=read(OUT/'execution_supervision.json');assert prior['exit_code']==0 and not prior['stop_reason']
        assert not (OUT/'review_supervision.json').exists()
        result=bounded('r20_6g_tsn.research.mainline_behavior_repair_real_equivalence_v1.review',cfg['review_seconds'],'review')
        write('review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('Read-only audit stopped: '+repr(result))
    print(dict(mode=mode,complete=True,seconds=monotonic()-start,supervision=result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['execute','review']);main(p.parse_args().mode)
