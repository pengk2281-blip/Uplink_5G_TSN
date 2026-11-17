"""Actual FineRuntime/factorized macro-record binding, then ONE fresh TRAIN0.

No updates, old partial loading, new data roles, or environment resume.
"""
import time
ENTER=time.perf_counter()
from collections import Counter,defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import pickle
import struct
import sys
import traceback
import types
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_collection_v2_20261030'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_collection_v1_20261030'
DATA=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_train0_collection_v1_20261030/data/TRAIN_0'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_factorized_collection_v2'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one freeze')
    parent=read(PREV/'protocol.json');prior=read(PREV/'review.json');cost=prior['costs']
    assert prior['complete'] is False and read(PREV/'results.json')['reason']=='CURRENT_PHASE_WALL'
    inputs=dict(parent['inputs'])
    for f in [Path(__file__),ROOT/'r20_6g_tsn/research/standard_nr_kj1_empty_menu_shortcut_v1.py',OUT/'PLAN.md',PREV/'protocol.json',PREV/'results.json',PREV/'review.json',PREV/'settlement.json',PREV/'task_cleanup.json',DATA/'manifest.json',DATA/'private_tape.jsonl']:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    manifest=read(DATA/'manifest.json')
    p=dict(id='KJ1_ACTUAL_FACTORIZED_TRAIN0_COLLECTION_V2_20261030',
        authorization='user: empty-menu shortcut and equivalence,1800s,one fresh same-method TRAIN0,no partial resume or training/tuning/VQ/NOMA/P2',
        inputs=inputs,learning=parent['learning'],seed=parent['seed'],method=parent['method'],
        namespace=manifest['namespace'],tape_sha256=manifest['sha256'],class_counts=manifest['class_counts'],
        UE=10000,payload_bytes=20,source_ms=1000,charged_ms=1005,
        budget=dict(current_phase_wall_seconds=1800,precollection_wall_seconds=120,aggregate_RSS_bytes=2*1024**3,
            replay_encoded_bytes=256*1024**2,output_bytes=512*1024**2,max_select_calls=26676,max_DG_grants=23712),
        budget_basis='prior actual tail extrapolation1400.6555s,1800s authorized finite cap;not guarantee or training budget',
        technical_actual_prefix_ms=2,technical_public_maintenance_root='epoch_100',attempts=1,
        inherited_lower=cost['cumulative_charge_lower_seconds'],inherited_occupancy=cost['cumulative_conservative_occupancy_seconds'],
        inherited_E1_lineage_spent=cost['E1_lineage_spent_including_engineering_seconds'],
        historical_management=dict(total=5700,reference_B=read(FULL/'review.json')['full_reference_B_seconds'],
            estimate='remaining >= 6*max(reference_B,complete_actor_collection_seconds)+120',
            screen_only_after_completion=True,not_an_execution_gate=True,not_calibrated_training_budget=True),
        training_authorized=False,optimizer_updates=0,backward_calls=0,EVAL_access=False,training_update_decoder_implemented=False,
        unknown_thresholds=dict(rho=None,delta=None,epsilon=None,backward_cost=None),
        NOMA=False,VQ=False,P2=False,on_scope_or_budget='stop, preserve incomplete with no terminal return/update; no free RA, retry, extension, denominator reduction or old-partial resume')
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();start=time.perf_counter();reg=read(OUT/'launch.json')['registration_seconds']
    if (OUT/'spec.json').exists():raise FileExistsError('one attempt')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+1790-reg)],
        workload='ACTUAL_FACTORIZED_TRAIN0_NO_UPDATE',wall_cap_seconds=1800-reg,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=p['budget']['aggregate_RSS_bytes'],inherited_lower=p['inherited_lower']+reg,
        inherited_occupancy=p['inherited_occupancy']+reg,inherited_evidence=str(OUT/'protocol.json'),
        inherited_evidence_sha256=sha(OUT/'protocol.json'),source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=None,training_updates=0))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def decode(blob,metadata):
    if len(blob)<16:raise ValueError('short macro record')
    n,m=struct.unpack_from('<QQ',blob)
    if n==0 or len(blob)!=16+n+m:raise ValueError('macro frame length')
    if (m==0)!=(metadata['child_index'] is None):raise ValueError('child schema')
    return dict(metadata,root_payload=blob[16:16+n],child_payload=blob[16+n:] if m else None)


class MacroStore:
    """Persist both stage menus; scalars remain bounded separate records."""
    def __init__(self,folder,limit):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'replay_payloads.bin';self.stream=self.path.open('xb')
        self.records=[];self.encoded_bytes=0;self.limit=limit

    def append(self,row,context):
        from r20_6g_tsn.research.standard_nr_kj1_factorized_policy_v1 import encode
        blob=encode(row)
        if self.encoded_bytes+len(blob)>self.limit:raise RuntimeError('DUAL_STAGE_REPLAY_CAP_NO_TRIM')
        meta={k:v for k,v in row.items() if k not in ('root_payload','child_payload')}
        meta.update(context,offset=self.stream.tell(),payload_bytes=len(blob),root_payload_bytes=len(row['root_payload']),
                    child_payload_bytes=len(row['child_payload']) if row['child_payload'] else 0)
        self.stream.write(struct.pack('<Q',len(blob))+blob);self.records.append(meta);self.encoded_bytes+=len(blob)
        return meta

    def load(self,index):
        self.stream.flush();meta=self.records[index]
        with self.path.open('rb') as source:
            source.seek(meta['offset']);length=struct.unpack('<Q',source.read(8))[0]
            if length!=meta['payload_bytes']:raise ValueError('outer length')
            return decode(source.read(length),meta)

    def finish(self,complete,terminal_return=None):
        if complete:
            if not self.records or terminal_return is None:raise ValueError('missing complete terminal')
            self.records[-1].update(reward=terminal_return,terminated=True)
        else:assert all(r['reward']==0 and not r['terminated'] for r in self.records)
        self.stream.flush();self.stream.close()
        with (self.folder/'replay_records.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
            for row in self.records:stream.write(json.dumps(row,separators=(',',':'))+'\n')
        return dict(records=len(self.records),encoded_bytes=self.encoded_bytes,physical_file_bytes=self.path.stat().st_size,
            payload_sha256=sha(self.path),metadata_sha256=sha(self.folder/'replay_records.jsonl'),complete=complete,
            update_eligible=False,training_requires_new_authorization_and_decoder=True,no_environment_resume=True)


class CollectionStop(RuntimeError):pass


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');reg=read(OUT/'launch.json')['registration_seconds']
    runner=policy=store=actions=None;phase='BINDING';collect_start=None;initial_digest=None;complete=False
    selections=grants=0;timings=defaultdict(float);section_times=Counter();modes=Counter();next_check=next_progress=0.
    def elapsed():return time.perf_counter()-spec['billing_entry_perf']+reg
    def guard():
        nonlocal next_check,next_progress
        now=time.perf_counter()
        if now>=deadline:raise CollectionStop('CURRENT_PHASE_WALL')
        if now<next_check:return
        next_check=now+.1
        if (OUT/'STOP_REQUEST.json').exists():raise CollectionStop('COOPERATIVE_STOP')
        if collect_start is None and elapsed()>p['budget']['precollection_wall_seconds']:raise CollectionStop('PRECOLLECTION_WALL')
        if now>=next_progress:
            if sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())>p['budget']['output_bytes']:raise CollectionStop('OUTPUT_CAP')
            atomic(OUT/'progress.json',dict(phase=phase,elapsed_seconds=elapsed(),collection_seconds=None if collect_start is None else now-collect_start,
                current_tick=getattr(getattr(runner,'runtime',None),'tick',None),selections=selections,grants=grants,
                records=len(store.records) if store else 0,replay_encoded_bytes=store.encoded_bytes if store else 0,
                modes=dict(modes),timings=dict(timings),factor_sections=dict(section_times),updates=0))
            next_progress=now+1
    def timed(label,fn,*args,**kwargs):
        guard();start=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:timings[label]+=time.perf_counter()-start
    try:
        import torch
        from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_development_tape_v1 as D
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO
        torch.set_num_threads(1)
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        S.FAULT_SINK=lambda snapshot:atomic(OUT/'private_scope_snapshot.json',snapshot)
        def new_policy():return SharedCandidatePPO(p['learning'],seed=p['seed'],feature_names=A.FEATURE_NAMES,max_buffer_bytes=p['budget']['replay_encoded_bytes'],guard=guard,allow_updates=False)
        raw=(DATA/'private_tape.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==p['tape_sha256']
        rows=tuple(json.loads(line) for line in raw.splitlines())
        def mapping(ue):
            word=int.from_bytes(hashlib.sha256((p['namespace']+'/'+str(ue)).encode()).digest()[:8],'big')
            u=word/2**64;one=u==1
            if one:u=math.nextafter(1.,0.)
            epoch,tail=D._inverse_uniform(u,*D._law());return epoch,one,tail
        validator=types.FunctionType(D.validate_rows.__code__,dict(D.validate_rows.__globals__,_event_mapping=mapping))
        qualification=validator(rows,guard=guard)
        assert qualification['qualified'] and Counter(r['class_id'] for r in rows)==Counter(p['class_counts'])
        atomic(OUT/'data_reuse.json',dict(namespace=p['namespace'],sha256=p['tape_sha256'],rows=len(rows),class_counts=p['class_counts'],
            old_partial_not_loaded=True,EVAL_access=False,private_not_actor_input=True))
        class Runner:
            inject_sources=C.CommonRunner.inject_sources
            evaluate=C.CommonRunner.evaluate
            def __init__(self):
                self.runtime=F.FineRuntime(mode='IDEAL_STRUCTURE');self.public=H.FactorizedAdapter(guard=guard)
                self._source_rows={};self.costs=Counter();self.cursor=0
            def advance(self,point):
                timed('environment_events',self.runtime.advance,point);additions=[]
                while self.cursor<len(self.runtime._public) and self.runtime._public[self.cursor][0]<point:
                    additions.append(self.runtime._public[self.cursor]);self.cursor+=1
                timed('public_observation',self.public.observe,point,additions)
            def commit(self,action):
                if action not in self.public.menu():raise CollectionStop('NONPHYSICAL_ACTION')
                timed('environment_commit',self.runtime.commit_action,action)
                timed('public_commit',self.public.commit,action)
        equivalence=[]
        def paired_select(learner,owner,label):
            guard(); before=learner.generator.get_state().clone()
            old=H.original.select(learner,owner); after=learner.generator.get_state().clone()
            learner.generator.set_state(before)
            new=H.select(learner,owner)
            assert old[0]==new[0] and old[1]==new[1]
            assert torch.equal(after,learner.generator.get_state())
            assert H.original.maintenance_options(owner)==H.maintenance_options(owner)
            equivalence.append(dict(label=label,empty=not bool(owner.menu().rows),used=owner.used,
                mode=new[1]['mode'],codec_prob_value_action_RNG_equal=True))
            return new
        # Disposable actual prefix binds the real runtime and framed disk data.
        test=new_policy();d0=test.parameter_digest();technical=Runner();technical.inject_sources(rows,guard)
        probe=MacroStore(OUT/'technical',p['budget']['replay_encoded_bytes']);probe_grants=0
        for point in C.control_ticks():
            if point>=p['technical_actual_prefix_ms']*A.MS:break
            technical.advance(point)
            while True:
                action,row,root,child,parts=paired_select(test,technical.public,'actual_prefix')
                probe.append(row,dict(tick=point,used=technical.public.used,kind=action.kind))
                if action.kind=='advance':break
                technical.commit(action);probe_grants+=1
        public=H.FactorizedAdapter(guard=guard)
        public.__dict__.update(pickle.loads((FULL/'full/public_roots/epoch_100.pkl').read_bytes())['public_state'])
        action,row,root,child,parts=paired_select(test,public,'active_maintenance')
        assert row['mode']=='MAINTENANCE'
        probe.append(row,dict(tick=public.tick,used=public.used,kind=action.kind,public_fixture_only=True))
        # Same public SR state with no control occasion, and used-8 empty view.
        public.observe(public.tick+1,[])
        assert not public.menu().rows
        paired_select(test,public,'no_occasion_with_pending_SR')
        assert any(e['empty'] and e['used']==8 for e in equivalence)
        assert any(e['mode']=='MAINTENANCE' for e in equivalence)
        atomic(OUT/'shortcut_equivalence.json',dict(status='PASS',cases=equivalence,
            complete_row_codec_and_rng_exact=True,old_sources_unchanged=True))
        for i in range(len(probe.records)):
            saved=probe.load(i)
            with torch.no_grad():lp,value=H.replay(test.model,saved)
            assert float(lp)==saved['log_prob'] and float(value)==saved['value']
        for fn in (H.update,test.update):
            try:fn()
            except ValueError:pass
            else:raise AssertionError('updates enabled')
        assert test.parameter_digest()==d0 and test.updates==0 and all(t.grad is None for t in test.model.parameters())
        actual_costs=technical.runtime.validation()['costs'];assert probe_grants>0
        info=probe.finish(False)
        atomic(OUT/'binding_validation.json',dict(status='PASS_ACTUAL_RUNNER_DUAL_STAGE_RECORD_BINDING',
            actual_prefix_ms=p['technical_actual_prefix_ms'],actual_DG_commits=probe_grants,actual_runtime_costs=actual_costs,
            public_maintenance_fixture=True,disk_records=len(probe.records),all_disk_log_prob_value_exact=True,
            same_profile_loader=R.load_profile is M.load_profile,one_macro_per_actual_action=True,
            parameters_unchanged=True,updates_forbidden=True,technical_replay=info,precollection_elapsed_seconds=elapsed()))
        del test,technical,probe,public,root,child
        F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        timings.clear()
        policy=new_policy();initial_digest=policy.parameter_digest();assert initial_digest==d0
        assert torch.equal(policy.generator.get_state(),torch.Generator().manual_seed(p['seed']).get_state())
        atomic(OUT/'initialization.json',dict(seed=p['seed'],policy_digest=initial_digest,from_zero_environment=True,
            fresh_RNG_after_disposable_validation=True,python=sys.executable,torch_version=str(torch.__version__)))
        runner=Runner();timed('source_injection',runner.inject_sources,rows,guard)
        phase='TRAIN0_COLLECT';collect_start=time.perf_counter();store=MacroStore(OUT,p['budget']['replay_encoded_bytes'])
        actions=(OUT/'actions.jsonl').open('x',encoding='utf-8',newline='\n')
        for point in C.control_ticks():
            guard();runner.advance(point)
            while True:
                guard();selections+=1
                if selections>p['budget']['max_select_calls']:raise CollectionStop('SELECT_CAP')
                action,row,root,child,parts=timed('factorized_select',H.select,policy,runner.public)
                if action not in runner.public.menu():raise CollectionStop('NONPHYSICAL_ACTION')
                context=dict(tick=point,used=runner.public.used,kind=action.kind,ue_ids=action.ue_ids,action_payload=dict(action.payload),
                    root_rows=root.menu.size if root else child.size,child_rows=child.size if root and child else 0,
                    factor_work=dict(root.work) if root else {})
                meta=timed('dual_stage_record',store.append,row,context)
                modes[row['mode']]+=1;section_times.update(parts)
                timed('action_persistence',actions.write,json.dumps(meta,separators=(',',':'))+'\n')
                if action.kind=='advance':break
                runner.commit(action);grants+=1
                if grants>p['budget']['max_DG_grants']:raise CollectionStop('GRANT_CAP')
        runner.advance(C.CHARGED_END);guard();runner.costs.update(select_close_calls=selections,DG_commits=grants)
        evaluation=timed('offline_full_evaluation',runner.evaluate,guard)
        assert evaluation['generated']==11500 and {c:v['generated'] for c,v in evaluation['classes'].items()}==p['class_counts']
        checks=sorted({0,len(store.records)//2,len(store.records)-1,
            next((i for i,r in enumerate(store.records) if r['mode']=='MAINTENANCE'),0)})
        for i in checks:
            saved=store.load(i)
            with torch.no_grad():lp,value=H.replay(policy.model,saved)
            assert float(lp)==saved['log_prob'] and float(value)==saved['value']
        guard();complete=True
        duration=time.perf_counter()-collect_start
        remaining=5700-p['inherited_E1_lineage_spent']-elapsed()
        required=6*max(p['historical_management']['reference_B'],duration)+120
        result=dict(status='COMPLETE_ACTUAL_FACTORIZED_TRAIN0_NO_UPDATES',complete=True,collection_seconds=duration,
            evaluation=evaluation,actual_disk_replay_samples_checked=checks,
            historical5700_remaining_seconds=remaining,historical_required_estimate_seconds=required,
            historical_screen_pass=remaining>=required,training_ready=False)
    except BaseException as error:
        result=dict(status='INCOMPLETE_ACTUAL_FACTORIZED_COLLECTION_STOP',complete=False,phase=phase,reason=str(error),
            exception_type=type(error).__name__,traceback=traceback.format_exc(),last_tick=getattr(getattr(runner,'runtime',None),'tick',None),
            collection_prefix_seconds=None if collect_start is None else time.perf_counter()-collect_start,evaluation=None,training_ready=False)
    # Persist safely inside the reserved closeout time, never label a partial.
    phase='FINAL_PERSIST'
    if actions is not None:actions.flush();actions.close()
    if store is not None:
        manifest=store.finish(complete,result['evaluation']['timely']/11500 if complete else None)
        manifest.update(format='KJ1_FACTORIZED_MACRO_RECORDS_V1',initial_policy_digest=initial_digest,
            final_policy_digest=policy.parameter_digest(),terminal_return=result['evaluation']['timely']/11500 if complete else None)
        atomic(OUT/'replay_manifest.json',manifest)
    if policy is not None:
        assert policy.parameter_digest()==initial_digest and policy.updates==0 and not policy.buffer
        assert all(t.grad is None for t in policy.model.parameters())
        torch.save(dict(format='KJ1_FACTORIZED_COLLECTION_SESSION_V1',config=policy.config,model=policy.model.state_dict(),
            optimizer=policy.optimizer.state_dict(),generator=policy.generator.get_state(),seed=p['seed'],feature_names=policy.feature_names,
            updates=0,complete=complete,training_authorized=False,environment_resume=False,
            record_format='KJ1_FACTORIZED_MACRO_RECORDS_V1',protocol_sha256=sha(OUT/'protocol.json')),OUT/'collection_session.pt')
        if store is not None:
            manifest['session_sha256']=sha(OUT/'collection_session.pt')
            atomic(OUT/'replay_manifest.json',manifest)
    result.update(selections=selections,grants=grants,records=len(store.records) if store else 0,
        replay_encoded_bytes=store.encoded_bytes if store else 0,modes=dict(modes),timings=dict(timings),factor_sections=dict(section_times),
        parameters_unchanged=policy.parameter_digest()==initial_digest if policy and initial_digest else None,
        optimizer_updates=0,backward_calls=0,full_policy_episodes=int(complete),EVAL_access=False,
        training_update_decoder_implemented=False,training_authorized=False,old_partial_not_loaded=True)
    atomic(OUT/'results.json',result)
    return 0 if complete else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
