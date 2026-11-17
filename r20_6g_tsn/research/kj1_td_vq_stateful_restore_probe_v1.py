"""Targeted late nonempty-state restoration, within the original engineering cap."""
import time
ENTER=time.perf_counter()
from pathlib import Path
import json
import os
import subprocess
import sys
import traceback
from r20_6g_tsn.research import kj1_td_vq_integration_probe_v3 as P

BASE=P.OUT.parent
OUT=BASE/'stateful_restore'
MODULE='r20_6g_tsn.research.kj1_td_vq_stateful_restore_probe_v1'


def put(name,data):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');os.replace(tmp,path)


def worker(deadline,child=False):
    P.OUT=OUT
    torch,K,guard,make=P.setup(deadline)
    from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDRunner,TDSession
    from r20_6g_tsn.research.kj1_deterministic_recovery_v1 import five_rows
    if child:
        put('child_pid.json',dict(pid=os.getpid()))
        receipt=P.read(OUT/'late.json')
        session,fees=TDSession.restore(OUT,receipt,binding=receipt['binding'],learner=make(),guard=guard)
        put('child_before.json',session.semantic_digest())
        P.continue_session(session,guard);put('child_after.json',session.semantic_digest())
        return
    runner=TDRunner(role='TRAIN/TECHNICAL',use_vq=True,guard=guard,technical=True)
    runner.inject_sources(five_rows(K),guard)
    learner=make();before=learner.parameter_digest()
    session=TDSession(runner,learner,end_tick=5*K.A.MS,binding=dict(id='LATE_STATE_TECHNICAL_ONLY'),technical=True)
    saved=False;proof=None
    while not session.loop['complete']:
        guard()
        if session.loop['selection_attempts']>=256:raise ValueError('technical action cap')
        session.step()
        if not saved and runner.public.used>=1 and session.loop['open'] and runner.public.debt.entries and runner.paid_timely>0:
            receipt=session.save(OUT,'late',accounting=dict(technical=True,previous_engineering_upper=35.6846092))
            put('parent_before.json',session.semantic_digest())
            proof=dict(tick=runner.runtime.tick,used=runner.public.used,
                VQ_entries=len(runner.public.debt.entries),private_paid=runner.paid_timely,
                private_endpoint_log=len(runner.endpoint_log),recorded_macros=len(session.rows),
                public_cursor=runner.cursor,fees=receipt['accounting'])
            saved=True
    if not saved:raise AssertionError('nonempty mid-control checkpoint not reached')
    put('parent_after.json',session.semantic_digest())
    with (OUT/'child.stdout.log').open('w') as out,(OUT/'child.stderr.log').open('w') as err:
        subprocess.run([sys.executable,'-m',MODULE,'child',str(deadline)],cwd=P.ROOT,
            stdout=out,stderr=err,timeout=max(.01,deadline-time.perf_counter()),
            check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    for phase in ('before','after'):
        if P.read(OUT/f'parent_{phase}.json')!=P.read(OUT/f'child_{phase}.json'):
            raise AssertionError('nonempty-state cross-process mismatch '+phase)
    if learner.parameter_digest()!=before or learner.updates:raise AssertionError('weights changed')
    put('results.json',dict(status='PASS_NONEMPTY_STATE_INDEPENDENT_RESTORE',proof=proof,
        complete_future_trajectory_exact=True,optimizer_updates=0,business_episodes=0,
        technical_fresh_fixture=1,technical_checkpoint_suffix=1,
        future_receipt_heap_transport='covered separately by journal unit test',
        nonzero_Adam_transport='covered by artificial moment unit test without optimizer step'))


def supervise():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('single targeted check')
    paths=[Path(__file__),P.ROOT/'r20_6g_tsn/research/kj1_td_vq_runner_v1.py',
        P.ROOT/'r20_6g_tsn/research/kj1_td_joint_learner_v1.py',P.ROOT/'r20_6g_tsn/research/kj1_td_vq_public_v1.py',
        P.OUT/'protocol.json',P.OUT/'results.json',P.OUT/'settlement.json']
    bindings={str(p.relative_to(P.ROOT)):P.sha(p) for p in paths}
    put('protocol.json',dict(id='TARGETED_NONEMPTY_RESTORE',cap=40,active=35,inputs=bindings,
        reason='prior independent checkpoint was at tick0 with empty VQ; close nonempty integration coverage only',
        prior_engineering_upper=35.6846092,total_original_cap=180,
        no_training=True,no_business=True,no_repeat_unit_suite=True))
    status='FAILED';peak=0;memory=None;proc=None
    try:
        from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
        memory=MemoryProbe();deadline=ENTER+35
        with (OUT/'worker.stdout.log').open('w') as out,(OUT/'worker.stderr.log').open('w') as err:
            proc=subprocess.Popen([sys.executable,'-m',MODULE,'worker',str(deadline)],cwd=P.ROOT,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            while proc.poll() is None:
                if time.perf_counter()>=deadline or (OUT/'STOP_REQUEST.json').exists():raise TimeoutError('targeted cap')
                try:
                    rss=memory.rss()+memory.rss(proc.pid)
                    if (OUT/'child_pid.json').exists():
                        try:rss+=memory.rss(P.read(OUT/'child_pid.json')['pid'])
                        except OSError:pass
                    peak=max(peak,rss)
                    if rss>2*1024**3:raise MemoryError('aggregate cap')
                except OSError:
                    if proc.poll() is None:raise
                time.sleep(.1)
            if proc.returncode:raise RuntimeError('targeted verification failed')
        for p,h in bindings.items():
            if P.sha(P.ROOT/p)!=h:raise ValueError('input changed')
        status='COMPLETE_TECHNICAL_ONLY'
    except BaseException:
        (OUT/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    finally:
        if proc and proc.poll() is None:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=3)
        if memory:memory.close()
        put('settlement.json',dict(status=status,new_recorded_seconds=time.perf_counter()-ENTER,
            cap=40,peak_RSS=peak,no_training=True,no_business=True))


if __name__=='__main__':
    if len(sys.argv)>1:worker(float(sys.argv[2]),child=sys.argv[1]=='child')
    else:supervise()
