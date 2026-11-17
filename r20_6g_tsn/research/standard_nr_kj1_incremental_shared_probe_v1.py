"""One bounded no-episode engineering calibration, three exact-menu arms."""
import time
ENTER=time.perf_counter()
from collections import Counter,defaultdict
import gc
import json
from pathlib import Path
import pickle
import struct
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_incremental_shared_probe_v1_20261030'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_common_maintenance_collection_v1_20261030'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_incremental_shared_probe_v1'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one freeze')
    parent=read(PREV/'protocol.json');cost=read(PREV/'review.json')['costs'];inputs=dict(parent['inputs'])
    for f in [Path(__file__),Path(__file__).with_name('standard_nr_kj1_incremental_shared_menu_v1.py'),OUT/'PLAN.md',
              PREV/'protocol.json',PREV/'results.json',PREV/'review.json',PREV/'settlement.json',PREV/'task_cleanup.json',
              PREV/'replay_records.jsonl',PREV/'replay_payloads.bin',PREV/'replay_manifest.json']:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    rows=[json.loads(x) for x in (PREV/'replay_records.jsonl').read_text(encoding='utf-8').splitlines()]
    free=[i for i,r in enumerate(rows) if r['applied']['mode']=='FREE']
    maintain=[i for i,r in enumerate(rows) if r['applied']['mode']=='MAINTENANCE']
    chosen=sorted({free[0],max(free,key=lambda i:rows[i]['rows']),max(maintain,key=lambda i:rows[i]['rows']),len(rows)-1})
    p=dict(id='KJ1_INCREMENTAL_SHARED_MENU_ENGINEERING_V1_20261030',
        authorization='user: bounded instrumentation/batch/cross-commit same-semantics menu reduction, validate then calibrate; no full rerun/training/tuning/VQ/NOMA/P2',
        inputs=inputs,learning=parent['learning'],seed=42,roots={'epoch_0':1,'epoch_100':9,'epoch_250':1,'epoch_500':9,'epoch_750':9,'epoch_999':1},
        actual_replay_indices=chosen,wall_cap_seconds=600,validation_phase_wall_seconds=480,aggregate_RSS_bytes=2*1024**3,
        replay_bytes=256*1024**2,output_bytes=64*1024**2,attempts=1,
        arms=['old_shared','batch_only_clear_incremental_each_build','batch_plus_cross_commit'],
        budget_basis='prior complete 21-state verifier 309.57s/600s and common contract 6.20s; no dense old feature enumeration, at most30 public-root states plus6 same-tick observe and1 recovery fixture, no episode',
        calibration_gate=dict(three_roots=['epoch_100','epoch_500','epoch_750'],
            minimum_each_chain_speedup=1005/410,minimum_median_chain_speedup=3.,
            reason='1005/410 is required uniform-rate improvement scenario from old incomplete prefix; ceil to3 is local engineering headroom, not a full-trace prediction or scientific threshold'),
        inherited_lower=cost['cumulative_charge_lower_seconds'],inherited_occupancy=cost['cumulative_conservative_occupancy_seconds'],
        inherited_E1_lineage_spent=cost['conditional5700_spent_seconds'],
        no_complete_public_state_from_actual_partial=True,public_roots_are_reference_stress_fixtures_not_actual_TRAINO_resume=True,
        optimizer_updates=0,backward_calls=0,full_episodes=0,EVAL_access=False,VQ=False,NOMA=False,P2=False,
        on_failure='stop with partial evidence, no automatic repair/retry or change of gates; old stops and cumulative costs retained')
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();start=time.perf_counter();reg=read(OUT/'launch.json')['registration_seconds']
    if (OUT/'spec.json').exists():raise FileExistsError('one attempt')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+590-reg)],
        workload='EXACT_SHARED_MENU_INCREMENTAL_CALIBRATION_NO_EPISODE',wall_cap_seconds=600-reg,
        cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=p['aggregate_RSS_bytes'],
        inherited_lower=p['inherited_lower']+reg,inherited_occupancy=p['inherited_occupancy']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        business_endpoint_accesses=0,training_updates=0))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');cases=[];actual=[];phase='IMPORT';next_progress=0.
    def guard():
        nonlocal next_progress
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('ENGINEERING_WALL')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if phase!='CALIBRATION' and now-spec['billing_entry_perf']>p['validation_phase_wall_seconds']:raise TimeoutError('VALIDATION_WALL')
        if now>=next_progress:
            atomic(OUT/'progress.json',dict(phase=phase,cases=len(cases),elapsed=now-spec['billing_entry_perf'],optimizer_updates=0))
            next_progress=now+1
    try:
        import numpy as np
        import torch
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu,CountedDistribution,pack,unpack,replay_terms
        from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO
        from r20_6g_tsn.research import standard_nr_kj1_common_maintenance_v1 as old
        from r20_6g_tsn.research import standard_nr_kj1_incremental_shared_menu_v1 as new
        torch.set_num_threads(1)
        learner=SharedCandidatePPO(p['learning'],seed=42,feature_names=A.FEATURE_NAMES,max_buffer_bytes=p['replay_bytes'],guard=guard,allow_updates=False)
        digest=learner.parameter_digest();initial_rng=torch.Generator().manual_seed(42).get_state()
        def release():
            F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        def restore(raw,fast):
            a=(new.IncrementalSharedAdapter if fast else GroupedActiveAdapter)(guard=guard)
            a.__dict__.update(pickle.loads(raw)['public_state']);return a
        def measured(fn,*args):
            guard();start=time.perf_counter();value=fn(*args);elapsed=time.perf_counter()-start;guard();return value,elapsed
        def pipeline(menu):
            learner.buffer.clear();learner.buffer_bytes=0;learner.generator.set_state(initial_rng)
            index,lp,value=learner.select_menu(menu,record=True)
            return index,lp,value,learner.buffer[-1]['payload']
        def signature(menu):
            # Equality of these complete indexed blocks plus the inherited
            # materializer proves all row actions without 2x object expansion.
            def desc(d):return d[0],d[2],d[3],d[4],d[5]
            return [(starts.tobytes(),tuple((geo,tuple(desc(d) for d,_ in v)) for geo,v in variants.items()),geos)
                for starts,variants,geos in menu.blocks]
        def equal(left,right,lpayload,rpayload):
            assert left.size==right.size and lpayload==rpayload,'all ordered binary32 rows/counts/inverse/codec'
            assert left.view.rows==right.view.rows and left.view.cohorts==right.view.cohorts
            assert signature(left)==signature(right),'complete ordered action descriptors'
            assert left.ends==right.ends
            with torch.no_grad():
                ld=CountedDistribution(learner.model,left.features,left.multiplicities)
                rd=CountedDistribution(learner.model,right.features,right.multiplicities)
                assert torch.equal(ld.individual_log_probs,rd.individual_log_probs)
                assert ld.value==rd.value and ld.entropy()==rd.entropy()
                assert left.deterministic_index(ld.logits)==right.deterministic_index(rd.logits)
                assert abs(float((right.multiplicities.double()*rd.individual_log_probs.exp()).sum())-1)<1e-12
            assert left.action(left.size-1)==right.action(right.size-1)
        def validate(owners,name,step):
            physical=[];pipelines=[];costs={};work={};sections={}
            for arm,owner in zip(p['arms'],owners):
                if arm==p['arms'][1]:owner._clear_shared()
                menu,build=measured(SharedMenu if arm==p['arms'][0] else new.IncrementalSharedMenu,owner)
                stats,service=measured(pipeline,menu)
                physical.append(menu);pipelines.append(stats);costs[arm]=dict(build=build,pipeline=service,total=build+service)
                work[arm]=dict(menu.work);sections[arm]=dict(getattr(menu,'sections',{}))
            for i in (1,2):
                equal(physical[0],physical[i],pipelines[0][3],pipelines[i][3])
                assert pipelines[0][:3]==pipelines[i][:3]
                assert physical[0].action(pipelines[0][0])==physical[i].action(pipelines[i][0])
            # The ACTUAL common conditional contract is tested separately.
            (left,lmeta),lt=measured(old.applied_menu,owners[0])
            (right,rmeta),rt=measured(new.applied_menu,owners[2])
            assert lmeta==rmeta and pack(left)==pack(right)
            ls,lst=measured(pipeline,left);rs,rst=measured(pipeline,right)
            assert ls==rs
            if lmeta['mode']=='MAINTENANCE':
                assert left.options==right.options
                try:new.check_applied_action(owners[2],right,owners[2].menu().advance)
                except RuntimeError as exc:assert str(exc)=='common maintenance bypass'
                else:raise AssertionError('maintenance bypass')
            action=left.action(ls[0]);assert action==right.action(rs[0])
            new.check_applied_action(owners[2],right,action)
            reference=owners[0].rule_select();assert reference==owners[2].rule_select()
            with torch.no_grad():
                log,value,entropy=replay_terms(learner.model,rs[3],rs[0])
                assert float(log)==rs[1] and float(value)==rs[2] and torch.isfinite(entropy)
            case=dict(root=name,step=step,used=owners[0].used,physical_rows=physical[0].size,
                unique_rows=len(physical[0].features),costs=costs,work=work,sections=sections,
                applied_mode=lmeta,applied_rows=left.size,applied_old_seconds=lt+lst,applied_new_seconds=rt+rst,
                selected=action.action_id,reference=reference.action_id,exact_ordered_codec=True,
                exact_action_descriptor_blocks=True,exact_individual_probabilities=True,
                first_argmax_and_seeded_sample_equal=True,critic_entropy_replay_equal=True)
            cases.append(case);atomic(OUT/'partial.json',dict(cases=cases,actual=actual));guard()
            return action,physical[2],right
        for name,steps in p['roots'].items():
            phase=name;raw=(FULL/f'full/public_roots/{name}.pkl').read_bytes()
            assert sha(FULL/f'full/public_roots/{name}.pkl')==read(FULL/f'full/public_roots/{name}.json')['sha256']
            owners=[restore(raw,False),restore(raw,True),restore(raw,True)]
            for step in range(steps):
                action,physical,applied=validate(owners,name,step)
                if action.kind=='advance':break
                for a in owners:a.commit(action)
                for menu in (physical,applied):
                    try:menu.action(0)
                    except RuntimeError as exc:assert str(exc)=='STALE_SHARED_MENU_AFTER_COMMIT_OR_OBSERVE'
                    else:raise AssertionError('stale after commit')
            # Same-tick observe MUST clear even a populated incremental cache.
            assert owners[2]._shared_bases or owners[2].used==8
            for a in owners:a.observe(a.tick)
            assert not owners[2]._shared_bases and not owners[2]._shared_descriptors
            validate(owners,name+'_same_tick_observe',0)
            del owners,physical,applied;release()
        phase='strict_feedback_recovery'
        owners=[GroupedActiveAdapter(guard=guard),new.IncrementalSharedAdapter(guard=guard),new.IncrementalSharedAdapter(guard=guard)]
        for a in owners:a.observe(0)
        full=next(a for a in owners[0].menu() if a.kind=='full' and a.ue_ids[0]>=4)
        for a in owners:a.commit(full)
        v=dict(full.payload);receipt=A.span(v['epoch'],v['slot'],v['symbol'])[1]+A.DECODE
        failure=dict(ue=full.ue_ids[0],kind='PUSCH',grant_id=v['grant_id'],pid=v['pid'],crc='FAIL_OR_DTX',bsr=(),rlc=(),complete_protocols=())
        for a in owners:
            a.observe(receipt,((receipt,failure),));assert not a._states[full.ue_ids[0]].recoveries
            a.observe(receipt+1);assert a._states[full.ue_ids[0]].recoveries
            a.observe(next(t for t in A.control_ticks() if t>receipt))
        validate(owners,'strict_recovery',0)
        del owners;release()
        phase='actual_recorded_menu_replay'
        records=[json.loads(x) for x in (PREV/'replay_records.jsonl').read_text(encoding='utf-8').splitlines()]
        with (PREV/'replay_payloads.bin').open('rb') as stream:
            for index in p['actual_replay_indices']:
                row=records[index];stream.seek(row['offset']);length=struct.unpack('<Q',stream.read(8))[0]
                assert length==row['payload_bytes'];payload=stream.read(length)
                f,c,inverse=unpack(payload);vector=np.frombuffer(inverse.tobytes(),dtype='<u4')
                counts=np.bincount(vector,minlength=len(c));order=np.argsort(vector,kind='stable')
                assert np.array_equal(counts,c.numpy())
                offsets=np.empty(len(c)+1,dtype='<u8');offsets[0]=0;offsets[1:]=np.cumsum(counts)
                for group in range(len(c)):
                    members=order[int(offsets[group]):int(offsets[group+1])]
                    assert np.all(vector[members]==group) and np.all(members[1:]>members[:-1])
                with torch.no_grad():
                    lp,value,entropy=replay_terms(learner.model,payload,row['action'])
                assert float(lp)==row['log_prob'] and float(value)==row['value']
                actual.append(dict(index=index,mode=row['applied']['mode'],rows=row['rows'],unique_rows=len(f),
                    batch_members_exact=True,behavior_log_prob_value_exact=True))
        phase='CALIBRATION'
        calibration=[]
        for name in p['calibration_gate']['three_roots']:
            chain=[c for c in cases if c['root']==name]
            totals={arm:sum(c['costs'][arm]['total'] for c in chain) for arm in p['arms']}
            calibration.append(dict(root=name,states=len(chain),totals=totals,
                overall_speedup=totals[p['arms'][0]]/totals[p['arms'][2]],
                batch_only_speedup=totals[p['arms'][0]]/totals[p['arms'][1]],
                incremental_over_batch_speedup=totals[p['arms'][1]]/totals[p['arms'][2]]))
        import statistics
        speedups=[c['overall_speedup'] for c in calibration]
        worth=min(speedups)>=p['calibration_gate']['minimum_each_chain_speedup'] and statistics.median(speedups)>=3.
        assert learner.parameter_digest()==digest and learner.updates==0 and all(t.grad is None for t in learner.model.parameters())
        try:learner.update()
        except ValueError as exc:assert str(exc)=='UPDATES_NOT_AUTHORIZED_IN_COLLECTION_PHASE'
        else:raise AssertionError('updates allowed')
        result=dict(status='COMPLETE_EXACT_MENU_ENGINEERING_CALIBRATION',complete=True,cases=cases,actual_replay=actual,
            calibration=calibration,worth_next_full_cost_attempt=worth,median_chain_speedup=statistics.median(speedups),
            initial_policy_digest=digest,final_policy_digest=learner.parameter_digest(),parameters_unchanged=True,
            optimizer_updates=0,backward_calls=0,full_episodes=0,EVAL_access=False,actual_partial_environment_reconstructed=False,
            environment=dict(python=sys.executable,torch_version=str(torch.__version__),numpy_version=np.__version__,torch_threads=1))
    except BaseException as exc:
        result=dict(status='INCOMPLETE_MENU_ENGINEERING_STOP',complete=False,phase=phase,reason=str(exc),
            traceback=traceback.format_exc(),cases=cases,actual_replay=actual,worth_next_full_cost_attempt=False,
            optimizer_updates=0,backward_calls=0,full_episodes=0,EVAL_access=False)
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
