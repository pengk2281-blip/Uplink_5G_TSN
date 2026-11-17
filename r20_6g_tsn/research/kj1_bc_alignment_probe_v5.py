"""Single prospectively bounded causal root-representation diagnostic."""
import time
ENTER = time.perf_counter()
import copy
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v5 import atomic, read, sha

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
OUT=ART/'kj1_bc_root_alignment_v5_20261101'
CONTROL=ART/'kj1_bc_rank_fix_v3_20261101'
PREV=ART/'kj1_bc_completion_v2_20261101'
BASE=ART/'kj1_bc_incremental_v1_20261101'
IDENTITY='KJ1_CAUSAL_ROOT_REPRESENTATION_ALIGNMENT_V5_20261101'
MODULE='r20_6g_tsn.research.kj1_bc_alignment_probe_v5'
METER=ROOT/'r20_6g_tsn/research/kj1_bc_alignment_meter_v5.py'

def require(test, reason):
    if not test: raise ValueError(reason)

def dump_pickle(path, value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as stream:
        pickle.dump(value, stream, protocol=5); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp,path)
    return dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size)

def prepare():
    require(not (OUT/'protocol.json').exists(),'no replacement or automatic retry')
    import ast
    for name in ('kj1_bc_alignment_probe_v5.py','kj1_bc_alignment_meter_v5.py','kj1_bc_alignment_data_v5.py','kj1_bc_aligned_root_v5.py'):
        ast.parse((ROOT/'r20_6g_tsn/research'/name).read_text('utf-8'),filename=name)
    old=read(BASE/'protocol.json'); previous=read(PREV/'protocol.json')
    prior=read(CONTROL/'FINAL_AUDIT.json'); analysis=read(OUT/'analysis_fee.json')
    require(analysis['status']=='COMPLETE','rank analysis not complete')
    # Reusing an old equivalence proof requires its implementation to remain exact.
    for name,digest in previous['inputs'].items():
        if name.startswith('r20_6g_tsn/research/') or name.startswith('r20_6g_tsn/configs/'):
            require(sha(ROOT/name)==digest,'reused validated dependency changed '+name)
    cache_proof=read(CONTROL/'engineering_batch_v4/protocol.json')
    for name in ('kj1_bc_root_batch_cache_v4.py','kj1_bc_incremental_menu_v1.py','kj1_td_vq_public_v1.py'):
        path='r20_6g_tsn/research/'+name
        require(sha(ROOT/path)==cache_proof['inputs'][path],'validated cache dependency changed '+name)
    fixtures=old['fixtures'][:2]
    files=[OUT/x for x in ('PLAN.md','IMPLEMENTATION.md','analysis_binding.json','analysis_fee.json',
                           'analysis_result.json','payload_alignment_rows.json')]
    files += [CONTROL/'FINAL_AUDIT.json',CONTROL/'bc_after.json',CONTROL/'bc_latest.pkl',CONTROL/'protocol.json',CONTROL/'engineering_batch_v4/results.json',CONTROL/'engineering_batch_v4/protocol.json']
    files += [ROOT/'goals.md',ROOT/'THESIS_GOALS.md',BASE/'protocol.json',BASE/'equivalence.json',
        BASE/'initial_identity.json',BASE/'fit_samples.pkl',PREV/'protocol.json',PREV/'closeout_audit.json',
        PREV/'bc_latest.pkl',PREV/'bc_before.json',PREV/'bc_after.json',PREV/'new_fit/samples.pkl',PREV/'heldout/samples.pkl']
    for fixture in fixtures:
        folder=ROOT/fixture['folder']; receipt=fixture['receipt']
        require(receipt['binding']['role']=='TRAIN/0','fixed TRAIN0 technical roots')
        require(sha(folder/receipt['file'])==receipt['sha256'],'source checkpoint changed')
        files += [folder/(fixture['name']+'.json'),folder/receipt['file']]
    files += sorted((ROOT/'r20_6g_tsn/research').glob('*.py'))
    files += sorted((ROOT/'r20_6g_tsn/configs').rglob('*.json'))
    files += [ROOT/'r20_6g_tsn/tools/start_kj1_bc_alignment_task_v5.ps1']
    protocol=dict(id=IDENTITY,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        sources=previous['sources'],fixtures=fixtures,learning=old['learning'],seed=old['seed'],limits=old['limits'],
        original_constraints=old['original_constraints'],unknown_thresholds=old['unknown_thresholds'],
        initial_source=previous['sources'][0],expected_retained_bc_updates=24,
        discarded_restore_updates=1,targeted_free_roots=2,
        fit_samples=192,development_validation_samples=64,
        scientific_change='FREE root cohort features: best existing public legal grant instead of first witness; same v3 split actors',
        engineering_change='retain validated v4 batch root cache; new representation reference equality',
        full_business_comparison=False,confirmation_access=False,PPO_updates=0,
        whole_new_cap_seconds=1800,closeout_seconds=180,old_balance_added=0,
        prior=prior,analysis_cost=analysis,analysis_command_charge_seconds=4.3351288,control_snapshot_sha256=sha(CONTROL/'bc_latest.pkl'),automatic_retry=False)
    atomic(OUT/'protocol.json',protocol)
    frozen=OUT/'frozen_sources';frozen.mkdir()
    for name in ('kj1_bc_alignment_probe_v5.py','kj1_bc_alignment_meter_v5.py',
                 'kj1_bc_alignment_data_v5.py','kj1_bc_aligned_root_v5.py','kj1_bc_root_batch_cache_v4.py','kj1_bc_stage_scorer_v3.py'):
        (frozen/name).write_bytes((ROOT/'r20_6g_tsn/research'/name).read_bytes())
    start=time.perf_counter();pre=4.3351288+(start-ENTER)
    spec=dict(module=MODULE,args=['worker'],whole_new_cap_seconds=1800,
        prelaunch_new_seconds=pre,wall_cap_seconds=1800-pre,
        cooperative_grace_seconds=180,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        inherited_lower=prior['project_lower_seconds']+pre,
        inherited_occupancy=prior['project_conservative_seconds']+pre,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(METER),parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
    from r20_6g_tsn.research.kj1_bc_alignment_meter_v5 import validate_spec
    validate_spec(OUT)
    print(json.dumps(dict(ready=True,whole_cap=1800,prelaunch_seconds=pre,protocol_sha256=sha(OUT/'protocol.json'))))

def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    protocol=read(OUT/'protocol.json');spec=read(OUT/'spec.json')
    deadline=spec['billing_entry_perf']+spec['wall_cap_seconds']-180
    journal=AppendProgress(OUT/'progress.jsonl')
    phase='INPUT_CHECK';times={};result={};updates=technical=0;trainer=scratch=None;scratch_base=0;last_io=0.
    def guard():
        nonlocal last_io
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('frozen cumulative1800 active limit')
        if now-last_io>=.1:
            last_io=now
            if (OUT/'STOP_REQUEST.json').exists():raise TimeoutError('supervisor stop request')
    def publish(stage,**fields):
        journal.publish(dict(stage=stage,optimizer_updates=updates+technical,
            retained_bc_updates=updates,technical_optimizer_updates=technical,**fields))
    def timed(name,fn):
        nonlocal phase
        phase=name;publish(name);start=time.perf_counter()
        try:return fn()
        finally:
            times[name]=time.perf_counter()-start;atomic(OUT/'stages.json',dict(current=name,seconds=times))
    try:
        atomic(OUT/'worker_started.json',dict(pid=os.getpid(),protocol_sha256=sha(OUT/'protocol.json')))
        for path,digest in protocol['inputs'].items():
            guard();require(sha(ROOT/path)==digest,'frozen input changed '+path)
        from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
        torch,K=P.configure()
        from r20_6g_tsn.research import kj1_bc_stage_scorer_v3 as S
        from r20_6g_tsn.research import kj1_causal_teacher_bc_v1 as V1
        from r20_6g_tsn.research import kj1_bc_alignment_data_v5 as D
        from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest,Counted31Distribution,unpack31
        from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidateActorCritic
        model,reused,newfit,held=D.build(protocol,OUT,guard,publish,timed)
        fit=reused+newfit
        representation=timed('REPRESENTATION',lambda:V1.representation_audit(fit+held,guard=guard))
        atomic(OUT/'representation.json',representation)
        trainer=S.BoundedStageBC(model,fit,protocol['learning'],seed=protocol['seed'],training_identity=IDENTITY+'/BC',guard=guard)
        atomic(OUT/'routing_reuse.json',dict(prior=str(CONTROL/'routing_equivalence.json'),architecture_unchanged=True,full_routing_probe_not_repeated=True))
        def metrics():return S.evaluate_stratified(trainer.model,reused_fit=reused,new_fit=newfit,heldout=held,guard=guard)
        before=timed('BC_BEFORE',metrics);atomic(OUT/'bc_before.json',before)
        def train():
            nonlocal updates,technical,scratch,scratch_base
            while not trainer.complete:
                trainer.step();updates=trainer.updates
                receipt=dump_pickle(OUT/'bc_latest.pkl',trainer.snapshot())
                atomic(OUT/'bc_latest.json',dict(**receipt,retained_bc_updates=updates,identity=IDENTITY+'/BC'))
                if updates==1:dump_pickle(OUT/'bc_resume_boundary.pkl',trainer.snapshot())
                if updates==2:
                    with (OUT/'bc_resume_boundary.pkl').open('rb') as stream:boundary=pickle.load(stream)
                    require(boundary['optimizer']['state'] and boundary['offset']==32,'nonempty Adam and cursor')
                    scratch=S.BoundedStageBC(model,fit,protocol['learning'],seed=protocol['seed'],training_identity=IDENTITY+'/BC',guard=guard)
                    scratch.restore_snapshot(boundary);scratch_base=scratch.updates;scratch.step()
                    technical=scratch.updates-scratch_base
                    require(P.same_state(trainer.snapshot(),scratch.snapshot()),'restored stage optimizer/model/RNG/cursor mismatch')
                    atomic(OUT/'bc_resume.json',dict(passed=True,nonempty_Adam=True,complete_next_step_equal=True,
                        extra_discarded_technical_updates=technical,PPO_import_verified=False))
                publish('BC_FIT',epoch=trainer.epoch)
        timed('BC_FIT',train)
        require(updates==24 and technical==1,'fixed24 plus1 schedule')
        after=timed('BC_AFTER',metrics);atomic(OUT/'bc_after.json',after)
        def common_check():
            before_digest=content_digest(trainer.model.state_dict());rng=torch.random.get_rng_state().clone();heads=0
            for mode,headname in (('FREE_FACTORIZED','root'),('FREE_FACTORIZED','child'),('MAINTENANCE','root')):
                view=trainer.model.view(mode,headname)
                for network in (view.actor,view.critic):
                    first=next(layer for layer in network if isinstance(layer,torch.nn.Linear))
                    require(not bool(first.weight[:,28:31].ne(0).any()),'common fork VQ columns')
                sample=next(s for s in fit if s['mode']==mode and s[headname+'_payload'] is not None)
                features,counts,_=unpack31(sample[headname+'_payload']);probe=features.clone();probe[:,28:31]=1.
                with torch.no_grad():
                    a=Counted31Distribution(view,features,counts);b=Counted31Distribution(view,probe,counts)
                require(all(torch.equal(getattr(a,k),getattr(b,k)) for k in ('logits','group_probs','individual_log_probs','value')),'common fork changed by synthetic VQ')
                heads+=1
            require(before_digest==content_digest(trainer.model.state_dict()) and torch.equal(rng,torch.random.get_rng_state()),'common check mutated state/RNG')
            return dict(passed=True,routed_heads=heads,identical_common_snapshot_for_future_fork=True,
                common_snapshot_sha256=sha(OUT/'bc_latest.pkl'),two_arm_PPO_loading_verified=False,
                critic_unchanged=content_digest(trainer.model.critic.state_dict())==trainer.critic_digest,
                VQ_columns_zero=True,synthetic_mask_only=True,PPO_import_verified=False)
        atomic(OUT/'common_fork.json',timed('COMMON_FORK',common_check))
        shared=read(CONTROL/'bc_after.json')
        result.update(status='COMPLETE_BOUNDED_DIAGNOSTIC',
            initial_fit_nll=before['combined_fit_chain_nll'],old_representation_fit_nll=shared['combined_fit_chain_nll'],
            aligned_fit_nll=after['combined_fit_chain_nll'],
            initial_dev_nll=before['source_groups']['heldout']['metrics']['all']['teacher_forced_chain_nll'],
            old_representation_dev_nll=shared['source_groups']['heldout']['metrics']['all']['teacher_forced_chain_nll'],
            aligned_dev_nll=after['source_groups']['heldout']['metrics']['all']['teacher_forced_chain_nll'],
            new_delivery_effect=None,VQ_benefit=None,full_training_budget_authorized=False)
    except BaseException:
        result.update(status='INCOMPLETE_STOPPED',failed_phase=phase,traceback=traceback.format_exc(),automatic_resume=False)
        atomic(OUT/'failure.json',result)
    finally:
        if trainer is not None:updates=trainer.updates
        if scratch is not None:technical=scratch.updates-scratch_base
        unknown=any(x is not None and x.inflight for x in (trainer,scratch))
        result.update(optimizer_updates=None if unknown else updates+technical,retained_bc_updates=updates,
            technical_optimizer_updates=technical,scientific_optimizer_updates=updates,optimizer_boundary_unknown=unknown,
            PPO_updates=0,stage_seconds=times,full_business_comparison=False,paired=None,
            new_complete_business_trajectories=0,denominator_contract=11500,old_stops_preserved=True,
            unknown_thresholds=protocol['unknown_thresholds'])
        atomic(OUT/'results.json',result);publish(result['status']);journal.close()
    return 0 if result['status']=='COMPLETE_BOUNDED_DIAGNOSTIC' else 1

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise SystemExit('no implicit execution or resume')
