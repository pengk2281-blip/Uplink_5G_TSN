"""Frozen-root, complete-menu PPO interface cost probe. Never trains or runs an episode."""
import time
ENTER=time.perf_counter()
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rl_interface_cost_v1_20261030'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_rl_interface_cost_v1'


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists(): raise FileExistsError('already frozen')
    full=read(FULL/'full/protocol.json'); previous=read(FULL/'review.json')
    inputs=dict(full['inputs'])
    extra=[Path(__file__),OUT/'PLAN.md', FULL/'review.json',FULL/'settlement.json',FULL/'full/results.json',
        ROOT/'r20_6g_tsn/research/standard_nr_kj1_rl_learner_v1.py',
        ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rl_only_e1_v1_20261029/protocol.json',
        ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py']
    for name in ('epoch_0','epoch_100','epoch_250','epoch_500','epoch_750','epoch_999'):
        extra.extend(FULL/'full/public_roots'/(name+suffix) for suffix in ('.pkl','.json'))
    for f in extra:inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    old=read(ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rl_only_e1_v1_20261029/protocol.json')
    p=dict(id='KJ1_RL_INTERFACE_COST_V1_20261030',inputs=inputs,
        authorization='user: bounded actual RL menu/features/legalization/sampling/network cost check, no training/tuning/VQ/NOMA/P2 or repeated full reference',
        roots={'epoch_0':1,'epoch_100':9,'epoch_250':3,'epoch_500':3,'epoch_750':3,'epoch_999':1},
        scope='public saved-root diagnostic only; chosen untrained network action is NOT committed; original reference commits advance fixture within one observe',
        dynamic_wall_seconds=600,aggregate_RSS_bytes=2*1024**3,replay_bytes=256*1024**2,
        learning=old['learning'],seed=old['budget']['seed'],repetitions=3,
        runtime_python=r'C:\Users\KPP\miniconda3\envs\myenv\python.exe',
        inherited_lower=previous['cumulative_charge_lower_seconds'],inherited_occupancy=previous['cumulative_conservative_occupancy_seconds'],
        training_updates=0,full_episodes=0,unknown_contracts={'rho':None,'delta':None,'epsilon':None})
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for name,h in p['inputs'].items():assert sha(ROOT/name)==h,name
    return p


def prepare():
    p=verify();start=time.perf_counter()
    if (OUT/'spec.json').exists():raise FileExistsError('one launch')
    spec=dict(module=MODULE,args=['worker',str(start+590)],workload='PUBLIC_ROOT_INTERFACE_ONLY_NO_BUSINESS_EPISODE',
        wall_cap_seconds=600,cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=p['aggregate_RSS_bytes'],
        inherited_lower=p['inherited_lower']+read(OUT/'launch.json')['registration_seconds'],
        inherited_occupancy=p['inherited_occupancy']+read(OUT/'launch.json')['registration_seconds'],
        inherited_final_charge_unknown=True,inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0,training_updates=0)
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();cases=[];phase='IMPORT'; learner=None; checks=[]
    def guard():
        if time.perf_counter()>=deadline:raise TimeoutError('INTERFACE_WALL')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
    def timed(fn,*a,**kw):
        guard();start=time.perf_counter();value=fn(*a,**kw);elapsed=time.perf_counter()-start;guard();return value,elapsed
    try:
        import torch
        from dataclasses import replace
        from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidatePPO,_unpack_public_tensors,replay_roundtrip_case
        from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
        from r20_6g_tsn.research.standard_nr_kj1_fine_dg_v1 import FineReference
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        def make():return CandidatePPO(p['learning'],seed=p['seed'],feature_names=A.FEATURE_NAMES,max_buffer_bytes=p['replay_bytes'],guard=guard)
        learner,init_seconds=timed(make);evaluation,eval_init=timed(make);evaluation.freeze()
        initial_digest=learner.parameter_digest();checks.append(replay_roundtrip_case())
        environment=dict(python=sys.executable,python_version=sys.version,torch_version=str(torch.__version__),torch_threads=torch.get_num_threads(),device='cpu',feature_names=A.FEATURE_NAMES)
        for name,steps in p['roots'].items():
            phase=name
            blob=(FULL/'full/public_roots'/(name+'.pkl')).read_bytes();meta=read(FULL/'full/public_roots'/(name+'.json'))
            assert hashlib.sha256(blob).hexdigest()==meta['sha256'];saved=pickle.loads(blob)
            assert saved['protocol_sha256']==sha(FULL/'full/protocol.json')
            adapter=GroupedActiveAdapter(guard=guard);adapter.__dict__.update(saved['public_state'])
            assert not any(k in adapter.__dict__ for k in ('runtime','_messages','_source_rows','_ues','_cqf'))
            for step in range(steps):
                view,menu_view_seconds=timed(adapter.menu)
                actions,enumeration_seconds=timed(lambda:[a for a in view])
                assert actions and actions[-1].kind=='advance'
                if step==0:
                    reference=FineReference(guard=guard);reference.__dict__.update(saved['public_state'])
                    raw,raw_menu_seconds=timed(reference.menu)
                    assert tuple(actions)==tuple(raw)
                    del reference,raw
                else:raw_menu_seconds=None
                rows,feature_seconds=timed(adapter.features,actions)
                assert len(rows)==len(actions) and len(rows[0])==24
                inputs,conversion_seconds=timed(learner._inputs,rows)
                features,mask=inputs
                assert mask.all() and len(mask)==len(actions)
                with torch.no_grad():
                    (dist,value),forward_seconds=timed(learner.model,features,mask)
                assert abs(float(dist.probs.double().sum())-1)<1e-5
                with torch.no_grad():
                    padded=torch.cat((features,features[:1]));padded_mask=torch.cat((mask,torch.tensor([False])))
                    masked,_=learner.model(padded,padded_mask);assert masked.probs[-1]==0
                # Both old stochastic sampling and final deterministic action path.
                selections=[];eval_times=[]
                for _ in range(p['repetitions']):
                    selected,t=timed(learner.select,rows,deterministic=False,record=False)
                    index,logprob,v=selected;assert actions[index] in view;selections.append(t)
                    selected_eval,t=timed(evaluation.select,rows,deterministic=True,record=False)
                    assert selected_eval[0]==int(dist.logits.argmax());eval_times.append(t)
                selected,record_seconds=timed(learner.select,rows,deterministic=False,record=True)
                index,_,_=selected;assert actions[index] in view
                forged=replace(actions[index],action_id='FORGED-OUTSIDE-COMMON-MENU')
                assert forged not in view
                encoded=learner.buffer[-1]
                (decoded,decoded_mask),decode_seconds=timed(_unpack_public_tensors,encoded['payload'],encoded['rows'],24)
                assert decoded.numpy().tobytes()==features.numpy().tobytes() and decoded_mask.numpy().tobytes()==mask.numpy().tobytes()
                reference_action,rule_seconds=timed(adapter.rule_select)
                assert reference_action in view
                legalize_start=time.perf_counter();assert actions[index] in view;legalize_seconds=time.perf_counter()-legalize_start
                result=dict(root=name,step=step,tick=adapter.tick,used=adapter.used,rows=len(actions),
                    seconds=dict(menu_view=menu_view_seconds,complete_enumeration=enumeration_seconds,features=feature_seconds,
                        conversion=conversion_seconds,forward=forward_seconds,sampling_select_repetitions=selections,
                        frozen_select_repetitions=eval_times,select_and_replay_record=record_seconds,replay_decode=decode_seconds,
                        selected_legalization=legalize_seconds,reference_select=rule_seconds,original_menu_check=raw_menu_seconds),
                    replay_payload_bytes=len(encoded['payload']),raw_float32_and_mask_bytes=len(actions)*97,
                    reference_action=reference_action.action_id,stochastic_action=actions[index].action_id,
                    tests=dict(full_ordered_menu=True,complete_features=True,complete_mask=True,masked_invalid_probability_zero=True,
                        selected_legal=True,forged_rejected=True,replay_binary32_exact=True,deterministic_first_argmax=True))
                cases.append(result);atomic(OUT/'partial.json',dict(phase=phase,cases=cases))
                if reference_action.kind=='advance':break
                adapter.commit(reference_action)
            del adapter
        assert learner.parameter_digest()==initial_digest and learner.updates==0 and learner.completed_episode_updates==0
        assert all(t.grad is None for t in learner.model.parameters())
        result=dict(status='COMPLETE_INTERFACE_COST_CHECK_NO_TRAINING',complete=True,cases=cases,checks=checks,
            environment=environment,learner_initialization_seconds=init_seconds,evaluation_initialization_seconds=eval_init,
            parameters_unchanged=True,optimizer_updates=0,backward_calls=0,complete_episodes=0,
            measured_probe_replay_bytes=learner.buffer_bytes,parameter_digest=initial_digest)
    except BaseException as error:
        result=dict(status='INCOMPLETE_INTERFACE_CHECK_STOP',complete=False,phase=phase,reason=str(error),traceback=traceback.format_exc(),cases=cases,optimizer_updates=0,backward_calls=0,complete_episodes=0)
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
