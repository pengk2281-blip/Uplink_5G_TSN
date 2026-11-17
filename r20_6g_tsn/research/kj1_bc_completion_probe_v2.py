"""One prospectively bounded completion of common BC diagnostics, no business run."""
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
from types import SimpleNamespace
from collections import Counter
from r20_6g_tsn.research.kj1_durable_meter_v5 import atomic, read, sha

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
OUT=ART/'kj1_bc_completion_v2_20261101'
PREV=ART/'kj1_bc_incremental_v1_20261101'
OLD=ART/'kj1_td_vq_pair_v1_20261031'
RTG=ART/'kj1_rtg_recovery_v1_20261101'
IDENTITY='KJ1_COMMON_BC_COMPLETION_V2_20261101'
MODULE='r20_6g_tsn.research.kj1_bc_completion_probe_v2'
METER=ROOT/'r20_6g_tsn/research/kj1_bc_completion_meter_v2.py'
CAP=3600


def require(test, reason):
    if not test: raise ValueError(reason)


def dump_pickle(path, value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as stream:
        pickle.dump(value,stream,protocol=5); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp,path)
    return dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size)


def prepare():
    require(not (OUT/'protocol.json').exists(),'no protocol replacement or automatic retry')
    old=read(RTG/'protocol.json'); prior=read(PREV/'closeout_audit.json')
    sources=[]; files=[OUT/'PLAN.md',ROOT/'goals.md',ROOT/'THESIS_GOALS.md',RTG/'protocol.json',
        PREV/'protocol.json',PREV/'closeout_audit.json',PREV/'equivalence.json',
        PREV/'initial_identity.json',PREV/'fit_samples.pkl',PREV/'fit_labels.jsonl']
    for split,folder,rolling in (('new_fit',OLD/'no_vq_TRAIN0','rolling_0'),
                                 ('heldout',RTG/'no_vq_TRAIN1','rolling_1')):
        records={}
        for name in ('complete',rolling):
            receipt=read(folder/(name+'.json'))
            require(receipt['binding']['role'].startswith('TRAIN/'),'TRAIN assets only')
            require(sha(folder/receipt['file'])==receipt['sha256'],'source checkpoint hash')
            records[name]=receipt; files += [folder/(name+'.json'),folder/receipt['file']]
        sources.append(dict(split=split,folder=folder.relative_to(ROOT).as_posix(),rolling=rolling,
            receipts=records,per_window=32 if split=='new_fit' else 16))
    require(sha(PREV/'fit_samples.pkl')==prior['complete_sample_sha256'],'reused sample source changed')
    files += sorted((ROOT/'r20_6g_tsn/research').glob('*.py'))
    files += sorted((ROOT/'r20_6g_tsn/configs').rglob('*.json'))
    files += [ROOT/'r20_6g_tsn/tools/start_kj1_bc_completion_task.ps1']
    p=dict(id=IDENTITY,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        sources=sources,learning=old['learning'],seed=old['seed'],limits=old['limits'],
        original_constraints=old['original_constraints'],unknown_thresholds=old['unknown_thresholds'],
        new_wall_cap_seconds=CAP,closeout_seconds=180,old_balance_added=0,
        sampling_thresholds_ms=[125,375,625,875],reused_complete_fit=64,new_fit_labels=128,heldout_labels=64,
        expected_retained_bc_updates=24,expected_discarded_technical_updates=1,
        equivalence_reused=str(PREV/'equivalence.json'),teacher_differential_roots_per_source=2,
        teacher_rule='unchanged same-information public rule and primary-priority tie sets',
        scientific_scope='one common actor-only supervised BC fit on fixed TRAIN labels; not PPO or business efficacy',
        engineering_change='single public ranking pass, throttled stop IO, per-label durable feature/identity receipt',
        private_actor_information=False,full_business_comparison=False,PPO_updates=0,tuning=False,
        automatic_restart=False,prior=prior,
        budget_basis=dict(old_label_first_seconds=8.8717084,new_labels=192,
            conservative_label_component=1703.3680128,reconstruction_checks_allowance=600,
            BC_save_allowance=300,closeout=180,unallocated_margin=816.6319872,
            predicted_teacher_speedup_applied=False),
        full_training_budget_frozen=False)
    atomic(OUT/'protocol.json',p)
    frozen=OUT/'frozen_sources'; frozen.mkdir()
    for name in ('kj1_bc_completion_probe_v2.py','kj1_bc_completion_meter_v2.py',
        'kj1_causal_teacher_bc_v2.py','kj1_bc_train_public_states_v2.py','kj1_bc_v2_metrics.py',
        'kj1_bc_incremental_menu_v1.py','kj1_causal_teacher_bc_v1.py'):
        (frozen/name).write_bytes((ROOT/'r20_6g_tsn/research'/name).read_bytes())
    start=time.perf_counter(); pre=start-ENTER
    spec=dict(module=MODULE,args=['worker'],whole_new_cap_seconds=CAP,prelaunch_new_seconds=pre,
        wall_cap_seconds=CAP-pre,cooperative_grace_seconds=180,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        inherited_lower=prior['project_lower_seconds']+pre,
        inherited_occupancy=prior['project_conservative_seconds']+pre,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(METER),
        parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
    from r20_6g_tsn.research.kj1_bc_completion_meter_v2 import validate_spec
    validate_spec(OUT)
    print(json.dumps(dict(ready=True,total_cap=CAP,prelaunch_seconds=pre,protocol_sha256=sha(OUT/'protocol.json'))))


def load_public_transport(source, name, protocol, guard, want_model=False):
    """Validate full local checkpoint once, then release private/feature transport."""
    from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
    from r20_6g_tsn.research.kj1_bc_train_public_states_v2 import action_metadata
    receipt=source['receipts'][name]
    bundle=K.load_checkpoint(ROOT/source['folder'],receipt,receipt['binding'],guard)
    model=None
    if want_model:
        from r20_6g_tsn.research.kj1_bc_incremental_probe_v1 import fixture_learner
        from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
        state=bundle['session']
        require(state['updates']==0 and not state['optimizer']['state'] and
            state['update_cursor'] is None and not state['started_replays'],'source must have zero updates/Adam')
        initial=read(PREV/'initial_identity.json')
        learner=fixture_learner(protocol,receipt['binding'],guard)
        learner.model.load_state_dict(state['model']);model=learner.model
        require(learner.parameter_digest()==initial['initial_parameter_digest'],'original common initial model differs')
        atomic(OUT/'initial_identity.json',dict(source_sha256=receipt['sha256'],
            shared_model_Adam_evidence=sha(PREV/'initial_identity.json'),zero_updates=True,
            initial_parameter_digest=learner.parameter_digest(),old_permission_gates_unchanged=True))
    runner=bundle['runner']
    # The original bound runner.check would retain the entire private runtime.
    # This is an independent loaded public object; only rebind its wall guard.
    runner.public.guard=guard
    slim=dict(format=bundle['format'],binding=bundle['binding'],technical=bundle['technical'],
        private_not_actor_input=bundle['private_not_actor_input'],loop=bundle['loop'],end_tick=bundle['end_tick'],
        rows=[action_metadata(row) for row in bundle['rows']],
        runner=SimpleNamespace(role=runner.role,technical=runner.technical,public=runner.public,
            _source_rows=range(len(runner._source_rows)),cursor=runner.cursor,
            runtime=SimpleNamespace(_public=runner.runtime._public if name=='complete' else ())))
    del bundle,runner
    gc.collect()
    return slim,model


def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    protocol=read(OUT/'protocol.json');spec=read(OUT/'spec.json')
    deadline=spec['billing_entry_perf']+spec['wall_cap_seconds']-180
    journal=AppendProgress(OUT/'progress.jsonl')
    updates=technical=0;phase='INPUT_CHECK';stage_times={};results={};trainer=scratch=None
    scratch_base=0;last_io=0.;newfit=[];held=[];differentials=[]
    def guard():
        nonlocal last_io
        now=time.perf_counter()
        if now>=deadline: raise TimeoutError('bounded package active wall limit')
        if now-last_io>=.1:
            last_io=now
            if (OUT/'STOP_REQUEST.json').exists(): raise TimeoutError('supervisor stop request')
    def publish(stage,**fields):
        journal.publish(dict(stage=stage,optimizer_updates=updates+technical,
            retained_bc_updates=updates,technical_optimizer_updates=technical,**fields))
    def timed(name,fn):
        nonlocal phase
        phase=name;publish(name);start=time.perf_counter()
        try:return fn()
        finally:
            stage_times[name]=time.perf_counter()-start
            atomic(OUT/'stages.json',dict(current=name,seconds=stage_times))
    try:
        atomic(OUT/'worker_started.json',dict(pid=os.getpid(),protocol_sha256=sha(OUT/'protocol.json')))
        for path,digest in protocol['inputs'].items():
            guard();require(sha(ROOT/path)==digest,'frozen input changed '+path)
        import torch
        from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
        P.configure()
        from r20_6g_tsn.research import kj1_bc_train_public_states_v2 as R
        from r20_6g_tsn.research import kj1_causal_teacher_bc_v2 as T
        from r20_6g_tsn.research import kj1_causal_teacher_bc_v1 as V1
        from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as M
        from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter
        from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
        from r20_6g_tsn.research.kj1_bc_v2_metrics import evaluate_stratified,common_mask_fork_check
        with (PREV/'fit_samples.pkl').open('rb') as stream: reused=pickle.load(stream)
        require(len(reused)==64,'reuse exactly complete old64')
        for sample in reused:
            identity=sample['identity']; body={k:v for k,v in sample.items() if k!='identity'}
            require(content_digest(body)==identity,'reused sample identity')
        atomic(OUT/'reuse.json',dict(samples=64,asset_sha256=sha(PREV/'fit_samples.pkl'),
            menu_equivalence_sha256=sha(PREV/'equivalence.json'),broad_equivalence_repeated=False))
        model=None
        for source in protocol['sources']:
            split=source['split'];folder=OUT/split;folder.mkdir()
            complete,newmodel=timed(split+'_LOAD_COMPLETE',lambda:load_public_transport(source,'complete',protocol,guard,model is None))
            if model is None:model=newmodel
            rolling,_=timed(split+'_LOAD_ROLLING',lambda:load_public_transport(source,source['rolling'],protocol,guard))
            selection=R.fixed_window_indices(complete['rows'],thresholds_ms=protocol['sampling_thresholds_ms'],per_window=source['per_window'])
            atomic(folder/'selection.json',selection)
            samples=[];metadata=[]
            # First root of the first two frozen windows, never chosen by result.
            differential_indices={w['row_indices'][0] for w in selection['windows'][:2]}
            def collect(owner,point):
                guard()
                provenance=dict(role='TRAIN',source_id=source['folder']+'/complete',
                    checkpoint_sha256=source['receipts']['complete']['sha256'],
                    tape_sha256=source['receipts']['complete']['binding']['tape_sha256'],
                    split=split,source_row_index=point['row_index'])
                reference=None;refseconds=None
                if point['row_index'] in differential_indices:
                    refowner=copy.deepcopy(owner);refowner.__class__=PublicDebtAdapter
                    start=time.perf_counter();reference=V1.causal_teacher_label(refowner,source=provenance,guard=guard)
                    refseconds=time.perf_counter()-start
                    del refowner
                start=time.perf_counter();action,meta,sample=T.label(owner,provenance,guard)
                elapsed=time.perf_counter()-start
                if reference is not None:
                    require(action==reference[0] and sample==reference[2],'single-pass teacher action/full feature/target mismatch')
                    differentials.append(dict(split=split,row_index=point['row_index'],passed=True,
                        reference_seconds=refseconds,optimized_seconds=elapsed,
                        action_kind=action.kind,mode=meta['mode'],sample_identity=sample['identity']))
                    atomic(OUT/'teacher_equivalence.json',dict(roots=differentials,
                        complete=len(differentials)==4,scope='same fixed TRAIN roots, identical whole sample bytes and exact stable action'))
                meta.update(collection_seconds=elapsed,source_row_index=point['row_index'],
                    visible_public_record_count=point['visible_public_record_count'],future_feedback_passed=False,
                    behavior_action_id=point['action_id'],admission='QUARANTINED_UNTIL_PUBLIC_RECONSTRUCTION_PASS')
                index=len(samples);receipt=dump_pickle(folder/('%03d.pkl'%index),sample)
                atomic(folder/('%03d.json'%index),dict(**meta,asset=receipt))
                samples.append(sample);metadata.append(meta)
                atomic(folder/'manifest.json',dict(complete_samples=len(samples),source_cursor=point['row_index'],
                    last_sample_identity=sample['identity'],last_asset=receipt,admitted=False))
                publish(split+'_LABELS',complete_samples=len(samples),source_row=point['row_index'],tick=owner.tick)
            try:
                audit=timed(split+'_PUBLIC_LABELS',lambda:R.reconstruct_public_train(complete,
                    source['receipts']['complete']['binding'],selected_indices=selection['indices'],
                    guard=guard,on_state=collect,rolling_bundle=rolling,
                    rolling_receipt=source['receipts'][source['rolling']],adapter_transform=M.install))
            except R.PublicReconstructionError as exc:
                atomic(folder/'reconstruction_failure.json',dict(message=str(exc),audit=exc.audit));raise
            atomic(folder/'reconstruction.json',audit)
            asset=dump_pickle(folder/'samples.pkl',samples)
            info=dict(complete_samples=len(samples),admitted=True,asset=asset,
                label_seconds=sum(x['collection_seconds'] for x in metadata),
                modes=dict(Counter(x['mode'] for x in metadata)),kinds=dict(Counter(x['action_kind'] for x in metadata)),
                public_reconstruction_seconds=audit['wall_seconds']-audit['callback_seconds'])
            atomic(folder/'manifest.json',info)
            results[split+'_collection']=info
            if split=='new_fit':newfit=samples
            else:held=samples
            del complete,rolling,samples,metadata
            gc.collect()
        fit=list(reused)+newfit
        require(len(fit)==192 and len(held)==64,'complete frozen train/holdout labels')
        require(len(differentials)==4,'targeted teacher equality coverage')
        audit=timed('REPRESENTATION',lambda:V1.representation_audit(fit+held,guard=guard))
        atomic(OUT/'representation.json',audit)
        trainer=V1.BoundedBC(model,fit,protocol['learning'],seed=protocol['seed'],training_identity=IDENTITY+'/BC',guard=guard)
        def metrics():return evaluate_stratified(trainer.model,reused_fit=reused,new_fit=newfit,heldout=held,guard=guard)
        before=timed('BC_BEFORE',metrics);atomic(OUT/'bc_before.json',before)
        phase='BC_FIT';publish(phase);start=time.perf_counter();post1=None
        while not trainer.complete:
            trainer.step();updates=trainer.updates
            receipt=dump_pickle(OUT/'bc_latest.pkl',trainer.snapshot())
            atomic(OUT/'bc_latest.json',dict(**receipt,retained_bc_updates=updates,identity=IDENTITY+'/BC'))
            if updates==1:
                post1=dump_pickle(OUT/'bc_resume_boundary.pkl',trainer.snapshot())
            if updates==2:
                with (OUT/'bc_resume_boundary.pkl').open('rb') as stream:boundary=pickle.load(stream)
                require(boundary['optimizer']['state'] and boundary['offset']==32,'nonempty Adam/cursor resume fixture')
                scratch=V1.BoundedBC(model,fit,protocol['learning'],seed=protocol['seed'],training_identity=IDENTITY+'/BC',guard=guard)
                scratch.restore_snapshot(boundary);scratch_base=scratch.updates
                scratch.step();technical=scratch.updates-scratch_base
                require(P.same_state(trainer.snapshot(),scratch.snapshot()),'BC restored nonempty Adam/RNG/cursor next-step mismatch')
                atomic(OUT/'bc_resume.json',dict(passed=True,source=post1,
                    restored_nonempty_Adam=True,next_step_model_Adam_RNG_cursor_equal=True,
                    extra_discarded_technical_updates=technical,PPO_import_verified=False))
            publish(phase,epoch=trainer.epoch)
        stage_times['BC_FIT']=time.perf_counter()-start
        require(updates==24 and technical==1,'frozen finite update schedule')
        after=timed('BC_AFTER',metrics);atomic(OUT/'bc_after.json',after)
        mask=timed('COMMON_FORK',lambda:common_mask_fork_check(trainer.model,held[:1],guard=guard))
        common=trainer.snapshot();left=copy.deepcopy(common);right=copy.deepcopy(common)
        require(P.same_state(left,right),'common BC fork state mismatch')
        mask.update(identical_model_Adam_rng_cursor=True,common_snapshot_sha256=sha(OUT/'bc_latest.pkl'),
            critic_unchanged=content_digest(trainer.model.critic.state_dict())==trainer.critic_digest)
        atomic(OUT/'common_fork.json',mask)
        results.update(status='COMPLETE_BOUNDED_DIAGNOSTIC',genuine_priority_alias_heads=audit['genuine_priority_alias_heads'],
            fit_nll_improved=after['combined_fit_chain_nll']<before['combined_fit_chain_nll'],
            heldout_nll_improved=after['source_groups']['heldout']['metrics']['all']['teacher_forced_chain_nll']<before['source_groups']['heldout']['metrics']['all']['teacher_forced_chain_nll'],
            new_delivery_effect=None,VQ_benefit=None,full_training_budget_authorized=False)
    except BaseException:
        results.update(status='INCOMPLETE_STOPPED',failed_phase=phase,traceback=traceback.format_exc(),automatic_resume=False)
        atomic(OUT/'failure.json',results)
    finally:
        if trainer is not None:updates=trainer.updates
        if scratch is not None:technical=scratch.updates-scratch_base
        boundary_unknown=any(x is not None and x.inflight for x in (trainer,scratch))
        results.update(optimizer_updates=None if boundary_unknown else updates+technical,
            retained_bc_updates=updates,technical_optimizer_updates=technical,scientific_optimizer_updates=updates,
            optimizer_boundary_unknown=boundary_unknown,PPO_updates=0,stage_seconds=stage_times,
            full_business_comparison=False,paired=None,new_complete_business_trajectories=0,
            denominator_contract=11500,old_stops_preserved=True,unknown_thresholds=protocol['unknown_thresholds'])
        atomic(OUT/'results.json',results);publish(results['status']);journal.close()
    return 0 if results['status']=='COMPLETE_BOUNDED_DIAGNOSTIC' else 1


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise SystemExit('no implicit execution or resume')
