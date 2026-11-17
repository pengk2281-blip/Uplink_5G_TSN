import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone
from .common import *
from .resource_guard import working_set


def bounded(argv,seconds,name,cell=None):
    cfg=read(CONFIG);start=time.monotonic();peak=0;reason=None;phase_seen=None
    out=OUT/'logs'/f'{name}.out.log';err=OUT/'logs'/f'{name}.err.log';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as stdout,err.open('xb') as stderr:
        options=dict(cwd=str(ROOT),stdout=stdout,stderr=stderr)
        if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
        process=subprocess.Popen(argv,**options)
        while process.poll() is None:
            now=time.monotonic()
            if now-start>=seconds:reason='HARD_PHASE_TIME_LIMIT'
            try:
                rss=working_set(process.pid);peak=max(peak,rss)
                if rss>cfg['worker_memory_bytes']:reason='WORKING_SET_LIMIT'
            except OSError:
                if process.poll() is None:reason='RESOURCE_MONITOR_ERROR'
            if cell:
                p=OUT/'phases'/f'{cell}.json'
                if p.exists():
                    try:phase_seen=read(p)
                    except (PermissionError,ValueError):phase_seen=None
                    if phase_seen and phase_seen['phase']=='solver' and now-phase_seen['since']>=cfg['solver_seconds']:
                        reason='HARD_SOLVER_TIME_LIMIT'
            if reason:
                process.kill();process.wait(timeout=5);break
            time.sleep(.1)
        code=process.wait(timeout=5)
    return dict(exit_code=code,stop_reason=reason,seconds=time.monotonic()-start,budget_seconds=seconds,
                peak_working_set_bytes=peak,last_phase=phase_seen,process_scope='only this Popen child PID',
                stdout=out.relative_to(ROOT).as_posix(),stderr=err.relative_to(ROOT).as_posix())


def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('preserve the single registered finite attempt')
    cfg=read(CONFIG);source=ROOT/cfg['source_design'];bindings=dict(read(source)['bindings'])
    bindings[source.relative_to(ROOT).as_posix()]=sha(source)
    files=[CONFIG,PROTO,*Path(__file__).parent.glob('*.py')]
    files.extend([p for p in OUT.glob('*.json') if p.name not in ('entry.json','delivery_manifest.json')])
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check_bindings(bindings)
    import scipy.optimize._slsqp_py as scipy_source
    import scipy.optimize._slsqp as scipy_binary
    external={str(Path(p)):sha(Path(p)) for p in (scipy_source.__file__,scipy_binary.__file__)}
    write('entry.json',dict(config=cfg,utc=datetime.now(timezone.utc).isoformat(),bindings=bindings,external=external,
                           prospective_gate_adopted_for_finite_trial=True,original_methods_unchanged=True,
                           registered_cells=cells(cfg),training_permission=False,window_permission=False))


def main(phase_name):
    cfg=read(CONFIG)
    if phase_name=='execute':
        start=time.monotonic();freeze();completed=[];stop=None
        for cell in cells(cfg):
            remaining=cfg['execution_seconds_including_preparation']-(time.monotonic()-start)
            if remaining<=0:stop='TOTAL_EXECUTION_TIME_LIMIT';break
            result=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_behavior_repair_trial_v1.worker',cell],min(cfg['cell_seconds'],remaining),cell,cell)
            write('supervision/'+cell+'.json',result)
            if result['exit_code']!=0 or result['stop_reason']:
                stop=result['stop_reason'] or 'WORKER_ERROR';print('STOP',cell,stop,flush=True);break
            completed.append(cell);print('complete',cell,read(OUT/'cells'/f'{cell}.json')['status'],flush=True)
        check_bindings(read(OUT/'entry.json')['bindings'])
        write('execution.json',dict(completed=completed,expected_cells=cells(cfg),stop_reason=stop,seconds=time.monotonic()-start,
                                    complete=len(completed)==18,attempts=1,retries=0,training_permission=False))
        print('EXECUTION_CLOSED',len(completed),stop,flush=True)
    else:
        assert (OUT/'execution.json').exists() and not (OUT/'review_supervision.json').exists()
        result=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_behavior_repair_trial_v1.review'],cfg['review_seconds'],'review')
        write('review_supervision.json',result)
        if result['exit_code']!=0 or result['stop_reason']:raise RuntimeError('independent review blocked')
        print('REVIEW_CLOSED',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['execute','review']);main(parser.parse_args().phase)
