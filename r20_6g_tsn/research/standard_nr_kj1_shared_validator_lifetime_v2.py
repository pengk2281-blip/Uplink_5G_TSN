"""One bounded no-update validation of complete counted distributions/replay."""
import time
ENTER=time.perf_counter()
import gc
import hashlib
import json
from pathlib import Path
import pickle
import struct
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_shared_validator_lifetime_v2_20261030'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_shared_distribution_v1_20261030'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_shared_validator_lifetime_v2'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one freeze')
    old=read(PREV/'protocol.json');inputs=dict(old['inputs'])
    for f in [Path(__file__),OUT/'PLAN.md',PREV/'protocol.json',PREV/'results.json',PREV/'review.json',PREV/'settlement.json',PREV/'STOP_REQUEST.json',PREV/'task_cleanup.json']:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    prior=read(PREV/'review.json')['costs']
    p={k:v for k,v in old.items() if k not in ('inputs','id','authorization','inherited_lower','inherited_occupancy')}
    p.update(id='KJ1_SHARED_VALIDATOR_LIFETIME_V2_20261030',inputs=inputs,
        authorization='user continue: fix validator cache and object lifetime, preserve kernel/criteria/range; independent bounded validation, no training/full business',
        inherited_lower=prior['cumulative_charge_lower_seconds'],inherited_occupancy=prior['cumulative_conservative_occupancy_seconds'],
        repair_scope='validation only: original complete enumeration streamed by cohort; exact row/feature comparisons unchanged; both bound-method LRU caches cleared and GC collected after fixture objects released',
        parent_protocol_sha256=sha(PREV/'protocol.json'))
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();start=time.perf_counter()
    if (OUT/'spec.json').exists():raise FileExistsError('one execution')
    registration=read(OUT/'launch.json')['registration_seconds']
    spec=dict(module=MODULE,args=['worker',str(start+590-registration)],workload='SHARED_DISTRIBUTION_ENGINEERING_NO_TRAINING',wall_cap_seconds=600-registration,
        cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=p['aggregate_RSS_bytes'],
        inherited_lower=p['inherited_lower']+registration,inherited_occupancy=p['inherited_occupancy']+registration,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0,training_updates=0)
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();cases=[];numeric=None;phase='IMPORT';bench=[];release_events=[];memory=None
    def guard():
        if time.perf_counter()>=deadline:raise TimeoutError('SHARED_ENGINEERING_WALL')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
    def timed(fn,*args):
        guard();start=time.perf_counter();value=fn(*args);elapsed=time.perf_counter()-start;guard();return value,elapsed
    try:
        import torch
        from dataclasses import replace
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu,CountedDistribution,pack,unpack,replay_terms
        from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
        from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidatePPO
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research.standard_nr_kj1_fine_dg_v1 import FinePolicyMixin
        from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
        memory=MemoryProbe()
        def release():
            before=dict(fine=FinePolicyMixin._rows.cache_info().currsize,causal=A.CausalAdapter._rows.cache_info().currsize,RSS=memory.rss())
            FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();collected=gc.collect()
            after=dict(fine=FinePolicyMixin._rows.cache_info().currsize,causal=A.CausalAdapter._rows.cache_info().currsize,RSS=memory.rss())
            assert after['fine']==after['causal']==0
            release_events.append(dict(before=before,after=after,collected=collected))
            atomic(OUT/'release_events.json',release_events);guard()
        torch.set_num_threads(1)
        learner=CandidatePPO(p['learning'],seed=42,feature_names=A.FEATURE_NAMES,max_buffer_bytes=p['replay_bytes'],guard=guard)
        digest=learner.parameter_digest();generator=torch.Generator().manual_seed(42)
        def restore(state):
            a=GroupedActiveAdapter(guard=guard);a.__dict__.update(pickle.loads(pickle.dumps(state,protocol=5)));return a
        def public(a):
            excluded={'guard','_cached_menu','_action_class','_later_cache','_finish_cache','_negative_sr_cache','_class_tuple_cache'}
            return {k:v for k,v in a.__dict__.items() if k not in excluded and not k.startswith(('_inc_','_exact_','_idx_','_rank_'))}
        def fast_select(a):
            menu=SharedMenu(a)
            with torch.no_grad():dist=CountedDistribution(learner.model,menu.features,menu.multiplicities)
            index=menu.sample_index(dist,generator);action=menu.action(index);assert action in menu.view
            payload=pack(menu)
            return menu,dist,index,action,payload
        def validate(a,name,step):
            nonlocal numeric
            snapshot=public(a);(menu,dist,index,chosen,payload),fast_seconds=timed(fast_select,a)
            baseline=restore(snapshot)
            atomic(OUT/'last_fast.json',dict(root=name,step=step,seconds=fast_seconds,rows=menu.size,unique=len(menu.features),payload_bytes=len(payload)))
            enum_seconds=feature_seconds=0.;raw_rows=bytearray();expected_selected=None;i=0
            def original_pairs():
                nonlocal enum_seconds,feature_seconds
                view=baseline.menu()
                for cohort in view.cohorts:
                    actions,t=timed(view.for_cohort,cohort);enum_seconds+=t
                    rows,t=timed(baseline.features,actions);feature_seconds+=t
                    yield from zip(actions,rows)
                    del actions,rows
                    baseline._inc_cohorts.clear();baseline._inc_features.clear();baseline._clear_exact()
                rows,t=timed(baseline.features,(view.advance,));feature_seconds+=t
                yield view.advance,rows[0]
            for action,row in original_pairs():
                if i%2048==0:guard()
                assert menu.action(i)==action,'complete original action order'
                bits=struct.pack('<24f',*row)
                assert bits==menu.feature_bytes[menu.inverse[i]],'full binary32 rows'
                raw_rows.extend(bits)
                if i==index:expected_selected=action
                i+=1
            assert i==menu.size==sum(menu.counts)
            dense,conversion_seconds=timed(lambda:torch.frombuffer(raw_rows,dtype=torch.float32).reshape(-1,24))
            mask=torch.ones(menu.size,dtype=torch.bool)
            with torch.no_grad():
                old_dist,old_value=learner.model(dense,mask)
                dense_logits=learner.model.actor(dense).squeeze(-1)
                inverse=torch.frombuffer(bytearray(menu.inverse.tobytes()),dtype=torch.int32).to(torch.int64)
                gold_logp=dense_logits.double()-torch.logsumexp(dense_logits.double(),0)
                expanded=dist.individual_log_probs[inverse]
                mass=float((menu.multiplicities.double()*dist.individual_log_probs.exp()).sum())
                logits_error=float((dist.logits[inverse]-dense_logits).abs().max())
                logp_error=float((expanded-gold_logp).abs().max())
                pooled=dense.double().mean(0).float();gold_value=learner.model.critic(pooled).squeeze(-1)
                gold_entropy=-(gold_logp.exp()*gold_logp).sum()
                numeric=dict(root=name,step=step,rows=menu.size,unique=len(menu.features),
                    old_float32_probability_sum=float(old_dist.probs.double().sum()),
                    old_1e5_check_passed=abs(float(old_dist.probs.double().sum())-1)<1e-5,
                    stable_individual_mass=mass,stable_mass_error=abs(mass-1),
                    encoder_logits_max_abs_error=logits_error,individual_logp_max_abs_error=logp_error,
                    critic_gold_abs_error=float((dist.value-gold_value).abs()),old_critic_abs_difference=float((dist.value-old_value).abs()),
                    entropy_gold_abs_error=float((dist.entropy()-gold_entropy).abs()),
                    logit_min=float(dense_logits.min()),logit_max=float(dense_logits.max()))
                atomic(OUT/'last_numeric.json',numeric)
                t=p['tolerances']
                assert abs(mass-1)<t['stable_mass_abs']
                assert logits_error<t['float32_encoder_logits_abs'] and logp_error<t['log_prob_abs']
                assert numeric['critic_gold_abs_error']<t['critic_abs'] and numeric['entropy_gold_abs_error']<t['entropy_abs']
                assert menu.deterministic_index(dist.logits)==int(dense_logits.argmax()),'first argmax'
                zeros=torch.cat((menu.multiplicities,torch.tensor([0],dtype=torch.int64)))
                padded=CountedDistribution(learner.model,torch.cat((menu.features,menu.features[:1])),zeros)
                assert padded.group_probs[-1]==0
                selected_logp,selected_value,selected_entropy=replay_terms(learner.model,payload,index)
                assert selected_logp==dist.log_prob(index,menu.inverse)
                assert selected_value==dist.value and selected_entropy==dist.entropy()
            f,c,inv=unpack(payload)
            assert f.numpy().tobytes()==menu.features.numpy().tobytes() and c.tolist()==list(menu.counts) and inv==menu.inverse
            assert chosen==expected_selected and chosen in baseline.menu()
            assert replace(chosen,action_id='FORGED-OUTSIDE') not in baseline.menu()
            reference=a.rule_select();assert reference==baseline.rule_select()
            dense_payload=dense
            from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import _pack_public_tensors
            dense_packed,dense_pack_seconds=timed(_pack_public_tensors,dense_payload,mask)
            case=dict(root=name,step=step,used=a.used,logical_rows=menu.size,unique_feature_rows=len(menu.features),
                fast_seconds=fast_seconds,baseline_enumeration_seconds=enum_seconds,baseline_features_seconds=feature_seconds,
                baseline_conversion_seconds=conversion_seconds,baseline_pack_seconds=dense_pack_seconds,
                shared_replay_bytes=len(payload),old_replay_bytes=len(dense_packed),work=dict(menu.work),numeric=numeric,
                tests=dict(all_ordered_actions=True,all_binary32_rows=True,all_true_canonical_mask=True,logical_probabilities=True,
                    first_argmax=True,uniform_within_group=True,invalid_zero=True,selected_legality=True,codec_exact=True,replay_logprob_value_entropy=True),
                reference_action=reference.action_id,baseline_validation_streamed=True)
            cases.append(case);atomic(OUT/'partial.json',dict(cases=cases,benchmarks=bench))
            del dense,dense_payload,dense_packed,baseline,old_dist,inverse,raw_rows
            release();guard()
            return menu,reference
        for name,steps in p['roots'].items():
            phase=name;meta=read(FULL/'full/public_roots'/(name+'.json'));blob=(FULL/'full/public_roots'/(name+'.pkl')).read_bytes()
            assert hashlib.sha256(blob).hexdigest()==meta['sha256'];saved=pickle.loads(blob)
            assert saved['protocol_sha256']==sha(FULL/'full/protocol.json')
            a=restore(saved['public_state'])
            for step in range(steps):
                menu,reference=validate(a,name,step)
                if step==0 and name in ('epoch_100','epoch_500','epoch_750'):
                    snapshot=public(a)
                    for rep in range(3):
                        fresh=restore(snapshot);result,seconds=timed(fast_select,fresh)
                        bench.append(dict(root=name,repetition=rep,seconds=seconds,rows=result[0].size,unique=len(result[0].features),replay_bytes=len(result[-1])))
                        del fresh,result;release()
                if reference.kind=='advance':break
                a.commit(reference)
                try:menu.action(0)
                except RuntimeError as error:assert str(error)=='STALE_SHARED_MENU_AFTER_COMMIT_OR_OBSERVE'
                else:raise AssertionError('stale shared menu accepted')
                del menu;release()
            del a;release()
        # Inherited strict feedback/recovery fixture; no private runtime.
        phase='recovery_and_observe';a=GroupedActiveAdapter(guard=guard);a.observe(0)
        full=next(x for x in a.menu() if x.kind=='full' and x.ue_ids[0]>=4);a.commit(full)
        v=dict(full.payload);receipt=A.span(v['epoch'],v['slot'],v['symbol'])[1]+A.DECODE
        failure={'ue':full.ue_ids[0],'kind':'PUSCH','grant_id':v['grant_id'],'pid':v['pid'],'crc':'FAIL_OR_DTX','bsr':(),'rlc':(),'complete_protocols':()}
        a.observe(receipt,((receipt,failure),));assert not a._states[full.ue_ids[0]].recoveries
        a.observe(receipt+1);assert a._states[full.ue_ids[0]].recoveries
        next_tick=next(t for t in A.control_ticks() if t>receipt);a.observe(next_tick)
        menu,reference=validate(a,'public_recovery',0)
        assert any(menu.action(i).kind=='recovery' for i in range(menu.size))
        a.observe(next_tick)
        try:menu.action(0)
        except RuntimeError:pass
        else:raise AssertionError('stale after observe')
        assert learner.parameter_digest()==digest and learner.updates==0 and all(t.grad is None for t in learner.model.parameters())
        result=dict(status='COMPLETE_SHARED_DISTRIBUTION_ENGINEERING',complete=True,cases=cases,benchmarks=bench,
            environment=dict(python=sys.executable,torch_version=str(torch.__version__),threads=torch.get_num_threads()),
            parameters_unchanged=True,optimizer_updates=0,backward_calls=0,full_episodes=0,release_events=release_events)
    except BaseException as error:
        result=dict(status='INCOMPLETE_SHARED_DISTRIBUTION_STOP',complete=False,phase=phase,reason=str(error),
            traceback=traceback.format_exc(),last_numeric=numeric,cases=cases,benchmarks=bench,release_events=release_events,optimizer_updates=0,backward_calls=0,full_episodes=0)
    if memory is not None:memory.close()
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
