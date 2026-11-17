import os
import subprocess
import sys
from time import monotonic,sleep
from .common import *
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set


def bounded(task,cfg,end):
    start=monotonic();stop=None;peak=0;cap=min(cfg['child_seconds'],end-start)
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    with (logs/(task+'.out')).open('xb') as so,(logs/(task+'.err')).open('xb') as se:
        p=subprocess.Popen([sys.executable,'-m','r20_6g_tsn.research.mainline_slsqp_native_preflight_v1_1.worker',task],
              cwd=ROOT,stdout=so,stderr=se,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while p.poll() is None:
                now=monotonic()
                try:peak=max(peak,working_set(p.pid))
                except OSError:
                    if p.poll() is None:stop='RESOURCE_MONITOR_ERROR';break
                size=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
                if now>=end:stop='TOTAL_PREFLIGHT_TIME_LIMIT'
                elif now-start>=cap:stop='CHILD_TIME_LIMIT'
                elif peak>cfg['worker_memory_bytes']:stop='WORKING_SET_LIMIT'
                elif size>cfg['output_bytes']:stop='OUTPUT_LIMIT'
                if stop:break
                sleep(.1)
            if stop and p.poll() is None:p.kill()
            code=p.wait(timeout=5)
        except BaseException:
            if p.poll() is None:p.kill();p.wait(timeout=5)
            raise
    return dict(task=task,exit_code=code,stop_reason=stop,seconds=monotonic()-start,budget_seconds=cap,
                sampled_peak_working_set_bytes=peak,attempt=1,retries=0)


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['execution_seconds_including_preparation']
    if OUT.exists():raise FileExistsError('one preflight only; no overwrite')
    parent_path=ROOT/cfg['parent_manifest'];parent=read(parent_path);verify_until(parent,end)
    files=[parent_path,PLAN,PROTO,BASE/'research/mainline_slsqp_arity_setup.py',*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=parent['external'])
    write_at(OUT,'entry.json',entry);rows=[];failure=None
    from .signature_review import check_signature
    write_at(OUT,'signature_checks.json',check_signature())
    inherited=ROOT/cfg['inherited_installed_directory']
    names=[*sorted(p.name for p in inherited.glob('installed_*.*')),'small_installed.json','supervision_small_installed.json']
    for name in names:
        with (OUT/name).open('xb') as f:f.write((inherited/name).read_bytes())
    write_at(OUT,'inherited_baseline.json',dict(source=cfg['inherited_installed_directory'],files=names,
                                              solver_reruns=0,original_installed_cases=8))
    try:
        for task in cfg['order']:
            verify_until(entry,end);r=bounded(task,cfg,end);rows.append(r);write_at(OUT,'supervision_'+task+'.json',r)
            if r['stop_reason'] or r['exit_code']!=0:failure=r['stop_reason'] or 'CHILD_ERROR';break
        verify_until(entry,end)
    except Exception as e:failure=type(e).__name__+': '+str(e)
    write_at(OUT,'execution.json',dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,tasks=rows,
        unexecuted=cfg['order'][len(rows):],seconds=monotonic()-start,budget_seconds=cfg['execution_seconds_including_preparation'],
        retries=0,research_solver_calls=0,training_updates=0,new_research_trial_registered=False))
    print(dict(status='COMPLETED' if failure is None else 'STOPPED',tasks=len(rows),failure=failure))


if __name__=='__main__':main()
