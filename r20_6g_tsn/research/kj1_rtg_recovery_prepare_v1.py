"""Prospective admission of one RTG pair; no business rollout on preparation."""
import time
ENTER=time.perf_counter()
import json,sys,copy,subprocess,traceback
from pathlib import Path
from fractions import Fraction
from r20_6g_tsn.research import kj1_td_vq_pair_v1 as OLD
from r20_6g_tsn.research import kj1_rtg_recovery_v1 as NEW
from r20_6g_tsn.research.kj1_rtg_joint_learner_v1 import returns_to_go,bind_rtg
from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
ROOT=OLD.ROOT;OUT=NEW.OUT
atomic,read,sha,require=OLD.atomic,OLD.read,OLD.sha,OLD.require

def technical(deadline):
    from r20_6g_tsn.research.kj1_rtg_recovery_support_v1 import import_train0,migrate_initial,FastSession
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
    import pickle
    def guard():
        if time.perf_counter()>deadline:raise TimeoutError('technical cap')
    torch,K=OLD.configure();p=read(OUT/'protocol.json');OLD.check_inputs(p,guard)
    require(returns_to_go([Fraction(1,11500),Fraction(0),Fraction(2,11500)])==(Fraction(3,11500),Fraction(2,11500),Fraction(2,11500)),'exact RTG')
    results={};steps=0
    for arm in ('no_vq','vq'):
        learner=NEW.make_learner(p,guard,arm=arm,updates=True)
        folder=OLD.OUT/(arm+'_TRAIN0');cp=OLD.checkpoint_receipt(folder)
        session,_=import_train0(folder,cp,learner=learner,guard=guard,protocol=p)
        session.binding=dict(session.binding,protocol_sha256=sha(OUT/'protocol.json'))
        replay=bind_rtg(session.replay());learner._admit_update(replay)
        require(abs(float(replay.targets[0])-float(sum(g.reward for g in replay.groups)))<1e-7,'RTG total')
        state=learner.snapshot()
        for field,value in (('updates',1),('training_identity','wrong')):
            bad=copy.deepcopy(state);bad[field]=value
            try:migrate_initial(bad,source_identity=state['training_identity'],target_identity=state['training_identity'])
            except ValueError:pass
            else:raise AssertionError('bad migration accepted')
        # Disposable real optimizer path, never retained as scientific training.
        learner.optimizer.zero_grad(set_to_none=True);loss,_=learner.loss(replay,[0,1]);loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.model.parameters(),p['learning']['max_grad_norm'])
        learner.optimizer.step();steps+=1
        updated=learner.snapshot();clone=NEW.make_learner(p,guard,arm=arm,updates=True)
        clone.restore_snapshot(pickle.loads(pickle.dumps(updated)))
        require(OLD.same_state(updated,clone.snapshot()),'post-step Adam restore')
        results[arm]=dict(training_permission_path=True,initial_checkpoint=cp['sha256'],loss=float(loss.detach()),discarded_technical_steps=1)
        del replay,session,learner,clone
    # Actual mid-trajectory menu, same RNG and eight DG commits through observe.
    ptr=read(OLD.OUT/'active_checkpoint.json');folder=OLD.OUT/ptr['folder'];cp=ptr['receipt']
    ref_l=OLD.make_learner(p,guard,arm='vq',updates=False);fast_l=OLD.make_learner(p,guard,arm='vq',updates=False)
    ref,_=TDSession.restore(folder,cp,binding=cp['binding'],learner=ref_l,guard=guard)
    fast,_=FastSession.restore(folder,cp,binding=cp['binding'],learner=fast_l,guard=guard)
    times={'reference':0.,'optimized':0.};advance=0
    for i in range(18):
        guard();t=time.perf_counter();a=ref.step();times['reference']+=time.perf_counter()-t
        t=time.perf_counter();b=fast.step();times['optimized']+=time.perf_counter()-t
        require(a[0]==b[0] and a[1]==b[1],'action payload feature probability/value difference')
        require(torch.equal(ref_l.generator.get_state(),fast_l.generator.get_state()),'sampling RNG differs')
        if a[0].kind=='advance':advance+=1
    require(advance>=1 and ref.loop==fast.loop,'observe boundary not covered')
    require(content_digest(ref.semantic_digest())==content_digest(fast.semantic_digest()),'environment/queue/endpoint mismatch')
    atomic(OUT/'technical.json',dict(pass_=True,technical_optimizer_updates=steps,scientific_updates=0,arms=results,equivalence_steps=18,observe_boundaries=advance,timing_seconds=times,feature_work=dict(fast.runner.public.debt_cost)))

def prepare():
    OUT.mkdir(exist_ok=False)
    prior=read(ROOT/'r20_6g_tsn/artifacts/kj1_rtg_vq_pair_v1_20261101/settlement.json')
    p=read(OLD.OUT/'protocol.json');inputs=dict(p['inputs'])
    files=[ROOT/'r20_6g_tsn/research/kj1_rtg_recovery_support_v1.py',Path(__file__),Path(NEW.__file__),ROOT/'THESIS_GOALS.md',ROOT/'r20_6g_tsn/research/kj1_rtg_joint_learner_v1.py',ROOT/'r20_6g_tsn/research/kj1_rtg_recovery_meter_v1.py',ROOT/'r20_6g_tsn/tools/start_kj1_rtg_recovery_task.ps1']
    for arm in ('no_vq','vq'):
        files.extend(OLD.OUT/(arm+'_TRAIN0')/name for name in ('complete.pkl.gz','complete.json','results.json','stage_receipt.json'))
    inputs.update({str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in files})
    p.update(id=NEW.IDENTITY,authorization='latest direct user: independent quality/cost successor with evidence-based finite night budget',new_wall_cap_seconds=20000,prior=prior,inputs=inputs,stages=[dict(arm=a,kind=k) for a,k in NEW.STAGES],estimator='COMPLETE_OCCASION_RTG',engineering_recovery_of='kj1_rtg_vq_pair_v1_20261101',inherited_identity_spent=117.57914470008109,training_authorized=True,reused_initial_collection=str(OLD.OUT),learning=dict(p['learning']),baseline_rule='unchanged ideal structural reference, not deployment',cost_basis=dict(TRAIN1_seconds=[3380.7451802,3433.2153168],UPDATE_seconds_range=[650,724],EVAL_reference_seconds=3212.4884269,central_remaining_seconds=16000,hard_cap=20000,closeout=180,technical_cap=600),source='https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html#dont-let-the-past-distract-you')
    atomic(OUT/'protocol.json',p);atomic(OUT/'rule_reuse.json',read(OLD.OUT/'rule_reuse.json'))
    try:
        with (OUT/'technical.stdout.log').open('w') as out,(OUT/'technical.stderr.log').open('w') as err:
            r=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.kj1_rtg_recovery_prepare_v1','technical',str(ENTER+600)],cwd=ROOT,stdout=out,stderr=err,timeout=max(.1,ENTER+600-time.perf_counter()),creationflags=subprocess.CREATE_NO_WINDOW)
        require(r.returncode==0,'technical failed; no business launch')
        NEW.check_inputs(p);start=time.perf_counter();pre=start-ENTER+117.57914470008109
        spec=dict(module=NEW.MODULE,args=['worker'],whole_new_cap_seconds=20000,prelaunch_new_seconds=pre,wall_cap_seconds=20000-pre,cooperative_grace_seconds=180,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),inherited_lower=prior['cumulative_charge_lower_seconds']+pre-117.57914470008109,inherited_occupancy=prior['cumulative_conservative_occupancy_seconds']+pre-117.57914470008109,inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_rtg_recovery_meter_v1.py'),parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
        atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
        from r20_6g_tsn.research.kj1_rtg_recovery_meter_v1 import validate_spec
        validate_spec(OUT)
        atomic(OUT/'admission.json',dict(ready=True,protocol_sha256=sha(OUT/'protocol.json'),prelaunch_seconds=pre,new_total_cap=20000))
        print(json.dumps(read(OUT/'admission.json')))
    except BaseException:
        atomic(OUT/'preflight_failure.json',dict(seconds=time.perf_counter()-ENTER,traceback=traceback.format_exc(),no_business_launched=True));raise
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='technical':technical(float(sys.argv[2]))
    else:raise SystemExit('unsupported')
