"""Independent budgeted completion of a frozen VQ EVAL checkpoint; never trains."""
import time
ENTER=time.perf_counter()
import json,sys,os,subprocess,traceback
from pathlib import Path
from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
ROOT=P.ROOT
SRC=P.OUT
OUT=P.ART/'kj1_td_vq_eval_suffix_v1_20261101'
MODULE='r20_6g_tsn.research.kj1_td_vq_eval_suffix_v1'
METER='r20_6g_tsn/research/kj1_td_vq_eval_suffix_meter_v1.py'
read,atomic,sha,require=P.read,P.atomic,P.sha,P.require

def admission(guard):
    p=read(SRC/'protocol.json');P.check_inputs(p,guard)
    q=read(OUT/'protocol.json')
    for path,h in q['inputs'].items():
        guard();require(sha(ROOT/path)==h,'source asset changed '+path)
    for pid in (36192,27780):require(not P.pid_alive(pid),'old process alive')
    require(read(SRC/'settlement.json')['final'],'original not settled')
    ptr=read(SRC/'active_checkpoint.json');cp=ptr['receipt']
    require(ptr['arm']=='vq' and ptr['stage']=='EVAL' and cp['tick']==24453120,'wrong continuation')
    require(cp['binding']['protocol_sha256']==sha(SRC/'protocol.json'),'original protocol')
    require(cp['binding']['role']=='EVAL/0' and cp['binding']['arm']=='vq','wrong data arm')
    require(cp['completed_commit_boundary'] and cp['private_not_actor_input'],'checkpoint boundary')
    return p,ptr

def restore(guard):
    p,ptr=admission(guard);P.configure()
    learner=P.make_learner(p,guard,arm='vq',updates=False)
    session,_=TDSession.restore(SRC/ptr['folder'],ptr['receipt'],binding=ptr['receipt']['binding'],learner=learner,guard=guard)
    require(not session.technical and session.runner.role=='EVAL/0','nonbusiness checkpoint')
    require(learner.updates==744 and session.end_tick==30873600,'update/endpoint')
    require(learner.parameter_digest()==ptr['receipt']['binding']['behavior_policy_digest'],'policy digest')
    learner.allow_updates=False;learner.freeze()
    return p,session

def verify():
    def guard():
        if time.perf_counter()>float(sys.argv[2]):raise TimeoutError('verification cap')
    p,s=restore(guard)
    before=content_digest(s.semantic_digest())
    receipt=s.save(OUT,'verification_transport',accounting={'no_business_steps':True})
    learner=P.make_learner(p,guard,arm='vq',updates=False)
    restored,_=TDSession.restore(OUT,receipt,binding=s.binding,learner=learner,guard=guard)
    require(before==content_digest(restored.semantic_digest()),'full state roundtrip differs')
    require(P.same_state(s.learner.snapshot(),learner.snapshot()),'model Adam RNG mismatch')
    atomic(OUT/'technical.json',dict(pass_=True,semantic_digest=before,new_updates=0,new_business_steps=0,source_tick=24453120))

def prepare():
    OUT.mkdir(exist_ok=True)
    require(not (OUT/'protocol.json').exists(),'protocol already frozen')
    files=[Path(__file__),ROOT/METER,ROOT/'r20_6g_tsn/tools/start_kj1_td_vq_eval_suffix_task.ps1']
    for name in ('protocol.json','settlement.json','results.json','active_checkpoint.json','stages.json','no_vq_EVAL/results.json','no_vq_EVAL/stage_receipt.json','no_vq_EVAL/complete.pkl.gz','vq_UPDATE1/complete.pkl.gz','vq_UPDATE1/complete.json','vq_EVAL/rolling_1.pkl.gz','vq_EVAL/rolling_1.json'):
        files.append(SRC/name)
    atomic(OUT/'protocol.json',dict(id='KJ1_VQ_EVAL_SUFFIX_20261101',new_cap_seconds=2400,technical_cap_seconds=180,closeout_seconds=180,source_tick=24453120,endpoint_tick=30873600,training=False,old_balance_added=0,authorization='latest user: after original stop assess cost and execute independent successor; complete missing evaluation first',inputs={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in files},cost_basis='209ms suffix at observed approximately 7 wall seconds per ms; 1463s central, 2400 total including validation and closeout; not a guarantee'))
    try:
        with (OUT/'technical.stdout.log').open('w') as out,(OUT/'technical.stderr.log').open('w') as err:
            r=subprocess.run([sys.executable,'-m',MODULE,'verify',str(ENTER+180)],cwd=ROOT,stdout=out,stderr=err,timeout=max(.1,ENTER+180-time.perf_counter()),creationflags=subprocess.CREATE_NO_WINDOW)
        require(r.returncode==0,'technical failed')
        prior=read(SRC/'settlement.json');start=time.perf_counter();pre=start-ENTER+4.8
        spec=dict(module=MODULE,args=['worker'],whole_new_cap_seconds=2400,prelaunch_new_seconds=pre,wall_cap_seconds=2400-pre,cooperative_grace_seconds=180,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),inherited_lower=prior['cumulative_charge_lower_seconds']+pre,inherited_occupancy=prior['cumulative_conservative_occupancy_seconds']+pre,inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),source_sha256=sha(ROOT/METER),parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
        atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
        from r20_6g_tsn.research.kj1_td_vq_eval_suffix_meter_v1 import validate_spec
        validate_spec(OUT)
        atomic(OUT/'admission.json',dict(ready=True,prelaunch_seconds=pre,cap=2400))
        print(json.dumps(read(OUT/'admission.json')))
    except BaseException:
        atomic(OUT/'preflight_failure.json',dict(seconds=time.perf_counter()-ENTER,traceback=traceback.format_exc()));raise

def worker():
    spec=read(OUT/'spec.json');deadline=spec['billing_entry_perf']+spec['wall_cap_seconds'];last_check=0.;session=None;closing=False;seq=0
    with (OUT/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid()),f)
    def guard():
        nonlocal last_check
        now=time.perf_counter()
        if now>=deadline-(4 if closing else 180):raise TimeoutError('SUFFIX_BUDGET_LIMIT')
        if now-last_check>=.1:
            last_check=now
            if not closing and (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
    def account():return dict(new_seconds=spec['prelaunch_new_seconds']+time.perf_counter()-spec['billing_entry_perf'],cap=2400,old_balance_added=0)
    def progress():
        nonlocal seq
        seq+=1
        record=dict(phase='EVAL',arm='vq',tick=session.runner.runtime.tick,optimizer_updates=0,scientific_optimizer_updates=0,retained_model_optimizer_updates=744,selections=session.loop['selection_attempts'],fees=account())
        with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps(dict(sequence=seq,record=record))+'\n')
    try:
        p,session=restore(guard)
        require(content_digest(session.semantic_digest())==read(OUT/'technical.json')['semantic_digest'],'cross-process full-state mismatch')
        initial=session.learner.snapshot();next_log=0.;next_save=time.perf_counter()+300
        while not session.loop['complete']:
            guard();require(session.loop['selection_attempts']<=p['limits']['selections'] and session.loop['grants']<=p['limits']['DG'],'action cap')
            session.step();now=time.perf_counter()
            if now>=next_log:progress();next_log=now+1
            if now>=next_save:
                cp=session.save(OUT,'rolling',accounting=account());atomic(OUT/'active_checkpoint.json',cp);next_save=now+300
        r=session.runner;r.costs['selections']=session.loop['selection_attempts'];r.costs['DG']=session.loop['grants'];ev=r.evaluate(guard)
        require(ev['generated']==11500 and ev['timely']==r.paid_timely,'endpoint count')
        require({c:v['timely'] for c,v in ev['classes'].items()}=={c:r.endpoint_counts[c] for c in ev['classes']},'class count')
        final=session.learner.snapshot()
        for k in ('model','optimizer','updates','completed_episode_updates'):require(P.same_state(initial[k],final[k]),'evaluation changed '+k)
        cp=session.save(OUT,'complete',accounting=account())
        atomic(OUT/'private_endpoint_log.json',r.endpoint_log)
        result=dict(complete=True,status='COMPLETE_SUFFIX',evaluation=ev,checkpoint=cp,optimizer_updates=0,scientific_optimizer_updates=0,retained_model_optimizer_updates=744,original_stop_preserved=True,fees=account(),VQ_work=dict(r.public.debt_cost),runner_timings=dict(r.timings))
    except BaseException:
        err=traceback.format_exc();closing=True;saved=None;save_error=None
        if session and session.runner.stable:
            try:saved=session.save(OUT,'stopped',accounting=account())
            except BaseException:save_error=traceback.format_exc()
        result=dict(complete=False,status='INCOMPLETE_SUFFIX_STOP',traceback=err,saved_checkpoint=saved,save_error=save_error,optimizer_updates=0,scientific_optimizer_updates=0,fees=account())
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] else 1

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='verify':verify()
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise SystemExit('unsupported command; no automatic resume')

