import os
import subprocess
import sys
from time import monotonic,sleep
from .common import OUT,ROOT,read,PLAN,freeze,write_at,verify_until
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set


def bounded(task,cfg,end):
    log=OUT/'logs';log.mkdir(exist_ok=True);start=monotonic();peak=0;reason=None
    cap=min(float(cfg['child_seconds']),max(0.,end-start));poll_max=0.;last=start
    argv=[sys.executable,'-m','r20_6g_tsn.research.mainline_slsqp_backend_audit_v1.worker',task]
    with (log/f'{task}.out').open('xb') as so,(log/f'{task}.err').open('xb') as se:
        options=dict(cwd=ROOT,stdout=so,stderr=se)
        if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
        process=subprocess.Popen(argv,**options)
        try:
            while process.poll() is None:
                now=monotonic();poll_max=max(poll_max,now-last);last=now
                try:memory=working_set(process.pid)
                except OSError:
                    if process.poll() is None:reason='RESOURCE_MONITOR_ERROR';break
                    memory=0
                peak=max(peak,memory)
                size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
                if now>=end:reason='TOTAL_AUDIT_TIME_LIMIT'
                elif now-start>=cap:reason='CHILD_AUDIT_TIME_LIMIT'
                elif memory>cfg['worker_memory_bytes']:reason='WORKING_SET_LIMIT'
                elif size>cfg['output_bytes']:reason='OUTPUT_LIMIT'
                if reason:break
                sleep(cfg['sampling_seconds'])
            if reason and process.poll() is None:process.kill()
            code=process.wait(timeout=5)
        except BaseException:
            if process.poll() is None:process.kill();process.wait(timeout=5)
            raise
    return dict(task=task,exit_code=code,stop_reason=reason,seconds=monotonic()-start,budget_seconds=cap,
                sampled_peak_working_set_bytes=peak,maximum_observed_poll_seconds=poll_max,
                attempt=1,retries=0,process_scope='owned hidden child only')


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['execution_seconds_including_preparation']
    cfg,entry=freeze(end);rows=[];failure=None
    try:
        for task in [c['id'] for c in cfg['controls']]+['prototype']:
            verify_until(entry,end)
            if monotonic()>=end:raise TimeoutError('execution audit budget; no retry')
            row=bounded(task,cfg,end);rows.append(row);write_at(OUT,f'supervision_{task}.json',row)
            if row['stop_reason'] or row['exit_code']!=0:
                failure=row['stop_reason'] or 'CHILD_ERROR';break
            if task!='prototype':
                v=read(OUT/f'{task}.json')
                if not (v['success'] and v['status']==0 and v['zero_solution'] and v['fun']==0):
                    failure='KNOWN_OPTIMUM_CHECK_FAILED';break
        verify_until(entry,end)
    except Exception as e:failure=type(e).__name__+': '+str(e)
    write_at(OUT,'execution.json',dict(status='COMPLETED' if failure is None else 'STOPPED',failure=failure,
        tasks=rows,total_seconds_including_preparation=monotonic()-start,budget_seconds=cfg['execution_seconds_including_preparation'],
        unexecuted=[c['id'] for c in cfg['controls'] if c['id'] not in [r['task'] for r in rows]],
        prototype_executed=any(r['task']=='prototype' for r in rows),retries=0,**cfg['closed']))
    print(dict(status='COMPLETED' if failure is None else 'STOPPED',tasks=len(rows),failure=failure))


if __name__=='__main__':main()
