"""Prospective admission of one RTG pair; no business rollout on preparation."""
import time
ENTER=time.perf_counter()
import json,sys,copy,subprocess,traceback
from pathlib import Path
from fractions import Fraction
from r20_6g_tsn.research import kj1_td_vq_pair_v1 as OLD
from r20_6g_tsn.research import kj1_rtg_vq_pair_v1 as NEW
from r20_6g_tsn.research.kj1_rtg_joint_learner_v1 import returns_to_go,bind_rtg
from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
ROOT=OLD.ROOT;OUT=NEW.OUT
atomic,read,sha,require=OLD.atomic,OLD.read,OLD.sha,OLD.require

def technical(deadline):
    def guard():
        if time.perf_counter()>deadline:raise TimeoutError('technical cap')
    torch,K=OLD.configure();p=read(OUT/'protocol.json');OLD.check_inputs(p,guard)
    require(returns_to_go([Fraction(1,11500),Fraction(0),Fraction(2,11500)])==(Fraction(3,11500),Fraction(2,11500),Fraction(2,11500)),'suffix return')
    results={};initial=None
    for arm in ('no_vq','vq'):
        folder=OLD.OUT/(arm+'_TRAIN0');receipt=OLD.checkpoint_receipt(folder)
        old=OLD.make_learner(p,guard,arm=arm,updates=False)
        s,_=TDSession.restore(folder,receipt,binding=receipt['binding'],learner=old,guard=guard)
        require(old.updates==0 and not old.started_replays and old.update_cursor is None,'zero update initial data')
        require(old.parameter_digest()==s.binding['behavior_policy_digest'],'onpolicy source')
        require(old.parameter_digest()==initial if initial else True,'two arms initial weights differ');initial=old.parameter_digest()
        new=NEW.make_learner(p,guard,arm=arm,updates=False);new.restore_snapshot(old.snapshot())
        for key in ('model','optimizer','generator','updates'):require(OLD.same_state(old.snapshot()[key],new.snapshot()[key]),'initial mapping '+key)
        s.learner=new;s.binding=dict(s.binding,protocol_sha256=sha(OUT/'protocol.json'),training_identity=NEW.IDENTITY+'/'+arm)
        replay=bind_rtg(s.replay());expected=float(sum(g.reward for g in replay.groups))
        require(abs(float(replay.targets[0])-expected)<1e-7,'initial exact return')
        require(float(replay.targets[-1])==float(replay.groups[-1].reward),'terminal exact reward')
        require(bool(torch.all(replay.targets[:-1]>=replay.targets[1:])),'nonnegative suffix monotonicity')
        state=new.snapshot();probe=new.technical_backward(replay,[0,1]);require(OLD.same_state(state,new.snapshot()),'dry gradient modified state')
        clone=NEW.make_learner(p,guard,arm=arm,updates=False);clone.restore_snapshot(state);require(OLD.same_state(clone.snapshot(),state),'RTG state restore')
        try:new._admit_update(replay)
        except ValueError:pass
        else:raise AssertionError('unauthorized update admitted')
        results[arm]=dict(initial_digest=initial,source_checkpoint=receipt['sha256'],opportunities=len(replay),reward_total=expected,probe=probe)
        del s,replay,old,new,clone
    atomic(OUT/'technical.json',dict(pass_=True,technical_optimizer_updates=0,scientific_updates=0,arms=results,no_environment_steps=True))

def prepare():
    OUT.mkdir(exist_ok=False)
    prior=read(ROOT/'r20_6g_tsn/artifacts/kj1_td_vq_eval_suffix_v1_20261101/settlement.json')
    p=read(OLD.OUT/'protocol.json');inputs=dict(p['inputs'])
    files=[Path(__file__),Path(NEW.__file__),ROOT/'THESIS_GOALS.md',ROOT/'r20_6g_tsn/research/kj1_rtg_joint_learner_v1.py',ROOT/'r20_6g_tsn/research/kj1_rtg_vq_pair_meter_v1.py',ROOT/'r20_6g_tsn/tools/start_kj1_rtg_vq_pair_task.ps1']
    for arm in ('no_vq','vq'):
        files.extend(OLD.OUT/(arm+'_TRAIN0')/name for name in ('complete.pkl.gz','complete.json','results.json','stage_receipt.json'))
    inputs.update({str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in files})
    p.update(id=NEW.IDENTITY,authorization='latest direct user: independent quality/cost successor with evidence-based finite night budget',new_wall_cap_seconds=20000,prior=prior,inputs=inputs,stages=[dict(arm=a,kind=k) for a,k in NEW.STAGES],estimator='COMPLETE_OCCASION_RTG',training_authorized=True,reused_initial_collection=str(OLD.OUT),learning=dict(p['learning']),baseline_rule='unchanged ideal structural reference, not deployment',cost_basis=dict(TRAIN1_seconds=[3380.7451802,3433.2153168],UPDATE_seconds_range=[650,724],EVAL_reference_seconds=3212.4884269,central_remaining_seconds=16000,hard_cap=20000,closeout=180,technical_cap=180),source='https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html#dont-let-the-past-distract-you')
    atomic(OUT/'protocol.json',p);atomic(OUT/'rule_reuse.json',read(OLD.OUT/'rule_reuse.json'))
    try:
        with (OUT/'technical.stdout.log').open('w') as out,(OUT/'technical.stderr.log').open('w') as err:
            r=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.kj1_rtg_prepare_v1','technical',str(ENTER+180)],cwd=ROOT,stdout=out,stderr=err,timeout=max(.1,ENTER+180-time.perf_counter()),creationflags=subprocess.CREATE_NO_WINDOW)
        require(r.returncode==0,'technical failed; no business launch')
        NEW.check_inputs(p);start=time.perf_counter();pre=start-ENTER
        spec=dict(module=NEW.MODULE,args=['worker'],whole_new_cap_seconds=20000,prelaunch_new_seconds=pre,wall_cap_seconds=20000-pre,cooperative_grace_seconds=180,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),inherited_lower=prior['cumulative_charge_lower_seconds']+pre,inherited_occupancy=prior['cumulative_conservative_occupancy_seconds']+pre,inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_rtg_vq_pair_meter_v1.py'),parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
        atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
        from r20_6g_tsn.research.kj1_rtg_vq_pair_meter_v1 import validate_spec
        validate_spec(OUT)
        atomic(OUT/'admission.json',dict(ready=True,protocol_sha256=sha(OUT/'protocol.json'),prelaunch_seconds=pre,new_total_cap=20000))
        print(json.dumps(read(OUT/'admission.json')))
    except BaseException:
        atomic(OUT/'preflight_failure.json',dict(seconds=time.perf_counter()-ENTER,traceback=traceback.format_exc(),no_business_launched=True));raise
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='technical':technical(float(sys.argv[2]))
    else:raise SystemExit('unsupported')
