"""Explicit common-maintenance successor and ONE fresh no-update TRAIN/0 collection."""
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
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_common_maintenance_collection_v1_20261030'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_train0_collection_v1_20261030'
E1=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rl_interface_cost_v1_20261030/E1_PLAN.frozen.json'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_common_maintenance_collection_v1'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one freeze')
    parent=read(PREV/'protocol.json');review=read(PREV/'review.json');e1=read(E1)
    assert review['status']=='ACTUAL_BINDING_PASS__TRAIN0_SR_SCOPE_EXIT_NO_UPDATES'
    inputs=dict(parent['inputs'])
    for f in [Path(__file__),Path(__file__).with_name('standard_nr_kj1_shared_ppo_v1.py'),
              Path(__file__).with_name('standard_nr_kj1_common_maintenance_v1.py'),OUT/'PLAN.md',
              PREV/'data/TRAIN_0/private_tape.jsonl',PREV/'data/TRAIN_0/manifest.json',PREV/'private_scope_snapshot.json',
              PREV/'results.json',PREV/'review.json',PREV/'settlement.json',E1,
              FULL/'full/public_roots/epoch_0.pkl',FULL/'full/public_roots/epoch_0.json']:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    p=dict(id='KJ1_COMMON_MAINTENANCE_COLLECTION_V1_20261030',authorization='user: analyze next step by goals then continue; explicitly register common paid maintenance successor, validate actual applied probabilities and attempt one fresh no-update TRAIN0 collection',
        inputs=inputs,learning=e1['learning'],seed=e1['seed'],namespace=e1['data']['TRAIN/0']['namespace'],
        class_counts=e1['fixed']['class_counts'],source_ms=1000,charged_ms=1005,UE=10000,payload_bytes=20,
        budget=dict(conditional_E1_wall_seconds=5700,precollection_wall_seconds=120,current_phase_wall_seconds=900,
                    replay_bytes=256*1024**2,aggregate_RSS_bytes=2*1024**3,output_bytes=512*1024**2,
                    max_select_calls=26676,max_DG_grants=23712),
        cost_gate=dict(reference_B=read(FULL/'review.json')['full_reference_B_seconds'],remaining_multiple=6,management_allowance_seconds=120,
            rule='5700-prior_spent-current_phase_elapsed >= 6*max(reference_B,actual_TRAIN0_collection_elapsed)+120; evaluate only after complete collection for changed applied-policy contract',
            prior_spent=review['costs']['conditional5700_spent_seconds'],not_an_early_stop=True,
            scope='management investment screen, not scientific feasibility or bound on update cost'),
        inherited_lower=review['costs']['cumulative_charge_lower_seconds'],inherited_occupancy=review['costs']['cumulative_conservative_occupancy_seconds'],
        method_contract='COMMON_FIFO_SR_UE_ALL_LEGAL_NEW_DG_CONDITIONAL_POLICY',
        physical_menu_unchanged=True,unrestricted_PPO_equivalence=False,source_tape_reused=True,
        engineering_checkpoint_ms=32,unknown_thresholds={'rho':None,'delta':None,'epsilon':None,'backward_cost':None},
        training_authorized=False,optimizer_updates_allowed=0,backward_calls_allowed=0,EVAL_access=False,
        attempts=1,on_failure='stop, preserve partial diagnostics/replay, no reward/update/retry/repair/extension; no denominator reduction or free RA',
        NOMA=False,VQ=False,P2=False)
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();start=time.perf_counter();registration=read(OUT/'launch.json')['registration_seconds']
    if (OUT/'spec.json').exists():raise FileExistsError('one attempt')
    spec=dict(module=MODULE,args=['worker',str(start+890-registration)],workload='COMMON_MAINTENANCE_TRAIN0_COLLECTION_NO_UPDATES',
        wall_cap_seconds=900-registration,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=p['budget']['aggregate_RSS_bytes'],
        inherited_lower=p['inherited_lower']+registration,inherited_occupancy=p['inherited_occupancy']+registration,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        business_endpoint_accesses=None,training_updates=0)
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


class CollectionStop(RuntimeError):pass


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');registration=read(OUT/'launch.json')['registration_seconds']
    phase='BINDING';collect_start=None;runner=None;policy=None;payload_file=None;action_file=None
    next_check=next_progress=0.;selections=grants=0;timings=defaultdict(float);offsets=[];complete=False
    initial_digest=None;initialization=None;mode_counts=Counter();choice_counts=Counter();checkpoint_saved=False
    def elapsed():return time.perf_counter()-spec['billing_entry_perf']+registration
    def guard():
        nonlocal next_check,next_progress
        now=time.perf_counter()
        if now>=deadline:raise CollectionStop('CURRENT_PHASE_WALL')
        if now<next_check:return
        next_check=now+.1
        if (OUT/'STOP_REQUEST.json').exists():raise CollectionStop('COOPERATIVE_STOP')
        if collect_start is None:
            if elapsed()>p['budget']['precollection_wall_seconds']:raise CollectionStop('PRECOLLECTION_WALL')
        if now>=next_progress:
            occupied=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
            if occupied>p['budget']['output_bytes']:raise CollectionStop('OUTPUT_BYTES_LIMIT')
            atomic(OUT/'progress.json',dict(phase=phase,elapsed_seconds=elapsed(),collection_seconds=None if collect_start is None else now-collect_start,
                current_tick=getattr(getattr(runner,'runtime',None),'tick',None),selections=selections,grants=grants,
                replay_records=len(policy.buffer) if policy else 0,replay_bytes=policy.buffer_bytes if policy else 0,
                optimizer_updates=0,backward_calls=0,timings=dict(timings),applied_modes=dict(mode_counts)))
            next_progress=now+1
    def timed(label,fn,*args,**kwargs):
        guard();start=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:timings[label]+=time.perf_counter()-start
    try:
        import torch
        from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO
        from r20_6g_tsn.research.standard_nr_kj1_common_maintenance_v1 import applied_menu,check_applied_action,validate_contract
        from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_development_tape_v1 as D
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        S.FAULT_SINK=lambda snapshot:atomic(OUT/'private_scope_snapshot.json',snapshot)
        def new_policy():return SharedCandidatePPO(p['learning'],seed=p['seed'],feature_names=A.FEATURE_NAMES,max_buffer_bytes=p['budget']['replay_bytes'],guard=guard,allow_updates=False)
        validation=timed('common_contract_validation',validate_contract,FULL,PREV,new_policy,guard)
        atomic(OUT/'binding_validation.json',validation)
        guard()
        policy=timed('policy_initialization',new_policy);initial_digest=policy.parameter_digest()
        assert initial_digest==validation['initial_policy_digest'] and torch.equal(policy.generator.get_state(),torch.Generator().manual_seed(p['seed']).get_state())
        initialization=dict(python=sys.executable,torch_version=str(torch.__version__),seed=p['seed'],policy_digest=initial_digest)
        atomic(OUT/'initialization.json',initialization)
        phase='DATA_REUSE_TRAIN0'
        folder=PREV/'data/TRAIN_0';manifest=read(folder/'manifest.json');raw=(folder/'private_tape.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest['sha256']
        rows=tuple(json.loads(line) for line in raw.splitlines())
        def mapping(ue):
            word=int.from_bytes(hashlib.sha256((p['namespace']+'/'+str(ue)).encode()).digest()[:8],'big')
            u=word/2**64;one=u==1
            if one:u=math.nextafter(1.,0.)
            epoch,tail=D._inverse_uniform(u,*D._law());return epoch,one,tail
        validator=types.FunctionType(D.validate_rows.__code__,dict(D.validate_rows.__globals__,_event_mapping=mapping))
        qualification=validator(rows,guard=guard)
        assert Counter(row['class_id'] for row in rows)==Counter(p['class_counts']) and qualification['qualified']
        atomic(OUT/'data_reuse.json',dict(source=str(folder/'private_tape.jsonl'),sha256=manifest['sha256'],
            namespace=p['namespace'],rows=len(rows),class_counts=p['class_counts'],EVAL_access=False,
            from_zero_environment=True,old_partial_replay_not_loaded=True))
        # Bind only the unchanged actual service/evaluator, not private policy inputs.
        class Runner:
            inject_sources=C.CommonRunner.inject_sources
            evaluate=C.CommonRunner.evaluate
            def __init__(self):
                self.runtime=F.FineRuntime(mode='IDEAL_STRUCTURE');self.public=GroupedActiveAdapter(guard=guard)
                self._source_rows={};self.costs=Counter();self.cursor=0
            def advance(self,point):
                timed('environment_events',self.runtime.advance,point)
                additions=[];records=self.runtime._public
                while self.cursor<len(records) and records[self.cursor][0]<point:
                    additions.append(records[self.cursor]);self.cursor+=1
                timed('public_observation',self.public.observe,point,additions)
        runner=Runner();timed('source_injection',runner.inject_sources,rows,guard)
        phase='TRAIN0_COLLECT';collect_start=time.perf_counter();guard()
        payload_file=(OUT/'replay_payloads.bin').open('xb');action_file=(OUT/'actions.jsonl').open('x',encoding='utf-8',newline='\n')
        for point in C.control_ticks():
            guard();runner.advance(point)
            if not checkpoint_saved and point>=p['engineering_checkpoint_ms']*A.MS:
                atomic(OUT/'live_checkpoint_32ms.json',dict(tick=point,ms=point/A.MS,
                    continued_same_live_environment=True,not_resume_or_shortened_denominator=True,
                    selections=selections,grants=grants,applied_modes=dict(mode_counts),
                    parameters_unchanged=policy.parameter_digest()==initial_digest,optimizer_updates=0))
                checkpoint_saved=True
            while True:
                guard();selections+=1
                if selections>p['budget']['max_select_calls']:raise CollectionStop('SELECT_CAP')
                menu,applied=timed('applied_menu_features',applied_menu,runner.public)
                index,log_prob,value=timed('policy_sample_and_record',policy.select_menu,menu,record=True)
                action=timed('selected_action',menu.action,index)
                check_applied_action(runner.public,menu,action)
                mode_counts[applied['mode']]+=1
                choice_counts[applied['mode']+'_'+('multiple' if menu.size>1 else 'singleton')]+=1
                payload=policy.buffer[-1]['payload'];offsets.append(payload_file.tell())
                timed('replay_persistence',payload_file.write,struct.pack('<Q',len(payload))+payload)
                entry=dict(tick=point,used=runner.public.used,action=action.action_id,index=index,logical_rows=menu.size,
                    unique_rows=len(menu.features),payload_bytes=len(payload),log_prob=log_prob,value=value,applied=applied)
                policy.buffer[-1].update(applied=applied)
                timed('action_persistence',action_file.write,json.dumps(entry,separators=(',',':'))+'\n')
                if action.kind=='advance':break
                timed('environment_commit',runner.runtime.commit_action,action)
                timed('public_commit',runner.public.commit,action);grants+=1
                if grants>p['budget']['max_DG_grants']:raise CollectionStop('GRANT_CAP')
        runner.advance(C.CHARGED_END);guard()
        runner.costs.update(select_close_calls=selections,DG_commits=grants)
        evaluation=timed('offline_full_evaluation',runner.evaluate,guard)
        assert evaluation['generated']==11500 and {c:v['generated'] for c,v in evaluation['classes'].items()}==p['class_counts']
        policy.finish_episode(evaluation['timely']/11500,complete=True)
        t0=time.perf_counter()-collect_start;remaining=5700-p['cost_gate']['prior_spent']-elapsed();required=6*max(p['cost_gate']['reference_B'],t0)+120
        complete=True
        result=dict(status='COMPLETE_TRAIN0_COLLECTION_NO_UPDATES',complete=True,collection_seconds=t0,
            evaluation=evaluation,cost_gate_passed=remaining>=required,remaining_seconds=remaining,required_management_seconds=required)
    except BaseException as error:
        result=dict(status='INCOMPLETE_TRAIN0_COLLECTION_STOP',complete=False,phase=phase,reason=str(error),exception_type=type(error).__name__,
            traceback=traceback.format_exc(),last_tick=getattr(getattr(runner,'runtime',None),'tick',None),
            collection_prefix_seconds=None if collect_start is None else time.perf_counter()-collect_start,evaluation=None,cost_gate_passed=False)
    # Persist partial diagnostics, never turn them into training labels or a resume point.
    phase='FINAL_PERSIST'
    for stream in (payload_file,action_file):
        if stream is not None:stream.flush();stream.close()
    if policy is not None:
        assert policy.parameter_digest()==initial_digest if initial_digest else policy.updates==0
        assert policy.updates==0 and all(t.grad is None for t in policy.model.parameters())
        with (OUT/'replay_records.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
            for i,row in enumerate(policy.buffer):
                meta={k:v for k,v in row.items() if k!='payload'};meta.update(offset=offsets[i] if i<len(offsets) else None,payload_bytes=len(row['payload']))
                stream.write(json.dumps(meta,separators=(',',':'))+'\n')
        policy.save_session(OUT/'collection_session.pt',bindings=dict(protocol_sha256=sha(OUT/'protocol.json'),namespace=p['namespace']),complete=complete)
        atomic(OUT/'replay_manifest.json',dict(complete=complete,update_eligible=False,complete_replay_only=complete,training_requires_new_authorization=True,records=len(policy.buffer),payload_bytes=policy.buffer_bytes,
            payload_sha256=sha(OUT/'replay_payloads.bin') if (OUT/'replay_payloads.bin').exists() else None,
            metadata_sha256=sha(OUT/'replay_records.jsonl'),session_sha256=sha(OUT/'collection_session.pt'),
            no_environment_resume=True,partial_replay_not_update_eligible=not complete,initial_policy_digest=initial_digest,final_policy_digest=policy.parameter_digest()))
    result.update(selections=selections,grants=grants,replay_records=len(policy.buffer) if policy else 0,replay_bytes=policy.buffer_bytes if policy else 0,
        parameters_unchanged=policy.parameter_digest()==initial_digest if policy and initial_digest else None,
        optimizer_updates=0,backward_calls=0,EVAL_access=False,timings=dict(timings),full_policy_episodes=int(complete),
        applied_modes=dict(mode_counts),choice_counts=dict(choice_counts),live_32ms_checkpoint=checkpoint_saved,
        training_authorized=False,unrestricted_PPO_equivalence=False)
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] and result['cost_gate_passed'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
