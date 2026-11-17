"""Actual shared-PPO/common runner binding and ONE no-update TRAIN/0 collection."""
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
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_train0_collection_v1_20261030'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_shared_validator_lifetime_v2_20261030'
E1=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rl_interface_cost_v1_20261030/E1_PLAN.frozen.json'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_train0_collection_v1'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one freeze')
    parent=read(PREV/'protocol.json');review=read(PREV/'review.json');e1=read(E1)
    assert review['status']=='PASS_COMPLETE_LOCAL_SHARED_DISTRIBUTION_VALIDATION__NO_TRAINING'
    inputs=dict(parent['inputs'])
    for f in [Path(__file__),Path(__file__).with_name('standard_nr_kj1_shared_ppo_v1.py'),OUT/'PLAN.md',
              PREV/'results.json',PREV/'review.json',PREV/'settlement.json',E1,
              FULL/'full/public_roots/epoch_0.pkl',FULL/'full/public_roots/epoch_0.json']:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    p=dict(id='KJ1_ACTUAL_TRAIN0_COLLECTION_V1_20261030',authorization='user: analyze next step by goals then continue; integrate actual PPO codec/common runner and first TRAIN0 collection, no parameter updates this phase',
        inputs=inputs,learning=e1['learning'],seed=e1['seed'],namespace=e1['data']['TRAIN/0']['namespace'],
        class_counts=e1['fixed']['class_counts'],source_ms=1000,charged_ms=1005,UE=10000,payload_bytes=20,
        budget=dict(conditional_E1_wall_seconds=5700,precollection_wall_seconds=120,current_phase_wall_seconds=900,
                    replay_bytes=256*1024**2,aggregate_RSS_bytes=2*1024**3,output_bytes=512*1024**2,
                    max_select_calls=26676,max_DG_grants=23712),
        cost_gate=dict(reference_B=read(FULL/'review.json')['full_reference_B_seconds'],remaining_multiple=6,management_allowance_seconds=120,
            rule='5700-current_phase_elapsed >= 6*max(reference_B,actual_TRAIN0_collection_elapsed)+120; use elapsed as necessary lower bound and stop as soon as impossible',
            scope='management investment screen, not scientific feasibility or bound on update cost'),
        inherited_lower=review['costs']['cumulative_charge_lower_seconds'],inherited_occupancy=review['costs']['cumulative_conservative_occupancy_seconds'],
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
    spec=dict(module=MODULE,args=['worker',str(start+890-registration)],workload='ACTUAL_TRAIN0_COLLECTION_NO_UPDATES',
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
    initial_digest=None;initialization=None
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
        else:
            t=now-collect_start;remaining=5700-elapsed();required=6*max(p['cost_gate']['reference_B'],t)+120
            if remaining<required:
                atomic(OUT/'cost_gate_unreachable.json',dict(elapsed=elapsed(),collection_elapsed=t,remaining=remaining,required_lower=required))
                raise CollectionStop('NECESSARY_REMAINING_COST_GATE_UNREACHABLE')
        if now>=next_progress:
            occupied=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
            if occupied>p['budget']['output_bytes']:raise CollectionStop('OUTPUT_BYTES_LIMIT')
            atomic(OUT/'progress.json',dict(phase=phase,elapsed_seconds=elapsed(),collection_seconds=None if collect_start is None else now-collect_start,
                current_tick=getattr(getattr(runner,'runtime',None),'tick',None),selections=selections,grants=grants,
                replay_records=len(policy.buffer) if policy else 0,replay_bytes=policy.buffer_bytes if policy else 0,
                optimizer_updates=0,backward_calls=0,timings=dict(timings)))
            next_progress=now+1
    def timed(label,fn,*args,**kwargs):
        guard();start=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:timings[label]+=time.perf_counter()-start
    try:
        import torch
        from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu,replay_terms,unpack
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
        # Actual codec adapter, without environment episode or training.
        test=new_policy();d0=test.parameter_digest();saved=pickle.loads((FULL/'full/public_roots/epoch_0.pkl').read_bytes())
        a=GroupedActiveAdapter(guard=guard);a.__dict__.update(saved['public_state']);menu=SharedMenu(a)
        index,log_prob,value=test.select_menu(menu,record=True);assert menu.action(index) in a.menu()
        with torch.no_grad():
            lp,v,entropy=replay_terms(test.model,test.buffer[-1]['payload'],index)
            assert float(lp)==log_prob and float(v)==value and torch.isfinite(entropy)
        try:test.update()
        except ValueError as error:assert str(error)=='UPDATES_NOT_AUTHORIZED_IN_COLLECTION_PHASE'
        else:raise AssertionError('update guard missing')
        assert test.parameter_digest()==d0 and test.updates==0 and all(t.grad is None for t in test.model.parameters())
        atomic(OUT/'binding_validation.json',dict(actual_shared_PPO_select_record=True,replay_log_prob_value=True,update_forbidden=True,
            same_profile_loader=R.load_profile is M.load_profile,probe_records=len(test.buffer),probe_replay_bytes=test.buffer_bytes,parameters_unchanged=True))
        del test,a,menu,saved
        F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        policy=timed('policy_initialization',new_policy);initial_digest=policy.parameter_digest()
        assert initial_digest==d0 and torch.equal(policy.generator.get_state(),torch.Generator().manual_seed(p['seed']).get_state())
        initialization=dict(python=sys.executable,torch_version=str(torch.__version__),seed=p['seed'],policy_digest=initial_digest)
        atomic(OUT/'initialization.json',initialization)
        phase='DATA_TRAIN0';folder=OUT/'data/TRAIN_0';folder.mkdir(parents=True,exist_ok=False)
        def mapping(ue):
            word=int.from_bytes(hashlib.sha256((p['namespace']+'/'+str(ue)).encode()).digest()[:8],'big')
            u=word/2**64;one=u==1
            if one:u=math.nextafter(1.,0.)
            epoch,tail=D._inverse_uniform(u,*D._law());return epoch,one,tail
        rows=[]
        for ue in range(10000):
            if ue%256==0:guard()
            rows.append(D._row(ue,'E2',mapping(ue)[0],f'E2:{ue:05d}'))
        for cls,(ue,period,offset) in D.PERIODIC.items():
            for n,epoch in enumerate(range(offset,1000,period)):rows.append(D._row(ue,cls,epoch,f'{cls}:{n:04d}'))
        rows=tuple(sorted(rows,key=D._order))
        validator=types.FunctionType(D.validate_rows.__code__,dict(D.validate_rows.__globals__,_event_mapping=mapping))
        qualification=validator(rows,guard=guard)
        assert Counter(row['class_id'] for row in rows)==Counter(p['class_counts'])
        raw=b''.join(D._canonical(row)+b'\n' for row in rows);(folder/'private_tape.jsonl').write_bytes(raw)
        atomic(folder/'manifest.json',dict(namespace=p['namespace'],sha256=hashlib.sha256(raw).hexdigest(),class_counts=p['class_counts'],total=len(rows),
            event_UE_count=qualification['event_UE_count'],qualified=qualification['qualified'],private_not_actor_input=True,
            law_sha256=hashlib.sha256(D._canonical([x.hex() for x in D._law()[0]])).hexdigest(),EVAL_not_accessed=True))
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
            while True:
                guard();selections+=1
                if selections>p['budget']['max_select_calls']:raise CollectionStop('SELECT_CAP')
                menu=timed('shared_menu_features',SharedMenu,runner.public)
                index,log_prob,value=timed('policy_sample_and_record',policy.select_menu,menu,record=True)
                action=timed('selected_action',menu.action,index)
                if action not in runner.public.menu():raise CollectionStop('ACTION_OUTSIDE_FULL_MENU')
                payload=policy.buffer[-1]['payload'];offsets.append(payload_file.tell())
                timed('replay_persistence',payload_file.write,struct.pack('<Q',len(payload))+payload)
                entry=dict(tick=point,used=runner.public.used,action=action.action_id,index=index,logical_rows=menu.size,
                    unique_rows=len(menu.features),payload_bytes=len(payload),log_prob=log_prob,value=value)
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
        t0=time.perf_counter()-collect_start;remaining=5700-elapsed();required=6*max(p['cost_gate']['reference_B'],t0)+120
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
        atomic(OUT/'replay_manifest.json',dict(complete=complete,update_eligible=complete and result['cost_gate_passed'],records=len(policy.buffer),payload_bytes=policy.buffer_bytes,
            payload_sha256=sha(OUT/'replay_payloads.bin') if (OUT/'replay_payloads.bin').exists() else None,
            metadata_sha256=sha(OUT/'replay_records.jsonl'),session_sha256=sha(OUT/'collection_session.pt'),
            no_environment_resume=True,partial_replay_not_update_eligible=not complete,initial_policy_digest=initial_digest,final_policy_digest=policy.parameter_digest()))
    result.update(selections=selections,grants=grants,replay_records=len(policy.buffer) if policy else 0,replay_bytes=policy.buffer_bytes if policy else 0,
        parameters_unchanged=policy.parameter_digest()==initial_digest if policy and initial_digest else None,
        optimizer_updates=0,backward_calls=0,EVAL_access=False,timings=dict(timings),full_policy_episodes=int(complete))
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] and result['cost_gate_passed'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
