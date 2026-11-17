from pathlib import Path
from fractions import Fraction as F
from dataclasses import asdict
from time import monotonic
import math,json,hashlib,sys
import numpy as np
import torch
from ..g8_online_lineage_admission_v1.model import Policy,Value,fingerprint,COUNTS
from ..g8_online_lineage_admission_v1.collector import collect
from ..g8_public_relation_stress_v2.encoder import encode
from ..g8_public_state_intervention_v1.run import MATCH,serialize
from ..stage8c4n.structure import label
from ..stage8c4.common import canonical
from ..stage8c4g.exact import ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...model.config import load_model_config
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_online_public_capture_v1'
PARENT=BASE/'artifacts/g8_online_lineage_admission_v1'
PROTO=BASE/'docs/G8_ONLINE_PUBLIC_CAPTURE_V1_PROTOCOL.md'
NAMES=('net.0.weight','net.0.bias','net.2.weight','net.2.bias','net.4.weight','net.4.bias')
MODES=('original_information','relation_count','relation_priority')


def archive_hash(arrays,prefix):
    h=hashlib.sha256()
    for name in NAMES:h.update(name.encode());h.update(arrays[prefix+name].tobytes())
    return h.hexdigest()


def review_parent(arrays,scenarios):
    ph=archive_hash(arrays,'initial_policy_');vh=archive_hash(arrays,'initial_value_')
    assert np.all(arrays['initial_policy_net.4.weight']==0) and np.all(arrays['initial_policy_net.4.bias']==0)
    assert np.all(arrays['initial_value_net.4.weight']==0) and np.all(arrays['initial_value_net.4.bias']==0)
    reviewed=[]
    for mode in MODES:
        for scenario in scenarios:
            cell=mode+'_'+scenario['id'];saved=read(PARENT/'trajectories'/f'{cell}.json');batch=read(PARENT/'batches'/f'{cell}.json')
            rows=saved['records'];steps=saved['transitions'];n=len(rows)
            assert len(steps)==n and steps[-1]['terminal']
            assert batch['policy_hash']==ph and batch['value_hash']==vh
            expected_generation='G8-ONLINE-ADMISSION-v1/'+mode+'/'+scenario['id'];assert batch['generation']==expected_generation
            flowids=sorted(v['flow_id'] for v in scenario['contracts']);types={v['flow_id']:v['contract'] for v in scenario['contracts']}
            time_ids=[i for i,v in enumerate(flowids) if types[v]=='A'];signal=[]
            for i,(row,step) in enumerate(zip(rows,steps)):
                assert row['tick']==step['action_tick'] and row['policy_hash']==ph and row['generation']==expected_generation
                assert batch['actions'][i]==row['action_index'] and batch['oldlogp'][i]==row['logp']
                assert row['mask'][row['action_index']] and abs(math.log(1/sum(row['mask']))-row['logp'])<1e-15
                numerical={k:row[k] for k in ('features','mask','action_index','logp')}
                independent_hash=hashlib.sha256(json.dumps(numerical,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
                assert independent_hash==batch['numerical_hashes'][i]
                z=[0.]*len(flowids);y=[0.]*len(flowids)
                for cost in step['vector_costs']:
                    assert step['action_tick']<=cost['release_tick']<=step['end_tick']
                    j=flowids.index(cost['flow_id']);z[j]+=float(F(cost['average_channel']))
                    if cost['time_channel_mask']:y[j]+=float(F(cost['time_normalized']))
                    else:assert cost['time_normalized'] is None
                signal.append(float(step['on_time_reward'])-sum(z)/len(z)-sum(y[j] for j in time_ids)/len(time_ids))
            assert np.max(np.abs(np.asarray(signal)-saved['signal']))<1e-12 and saved['oldvalue']==[0.]*n
            # Independent rational-discount series, values are zero from the archive.
            discount=F(99,100)*F(95,100)
            advantage=np.array([float(sum((discount**(j-i)*F(float(signal[j])) for j in range(i,n)),F())) for i in range(n)])
            normalized=(advantage-advantage.mean())/max(float(advantage.std()),1e-8)
            assert np.max(np.abs(advantage-saved['advantage']))<1e-10
            assert np.max(np.abs(advantage-batch['target_value']))<1e-10
            assert np.max(np.abs(normalized-batch['advantage']))<1e-10
            reviewed.append(dict(cell=cell,states=n,all_storage_lineage_checks_passed=True))
    return reviewed,ph,vh


def main():
    if OUT.exists():raise FileExistsError('one public capture')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],replay_trajectories=3,teacher_queries_per_implementation=96,
               new_training=False,old_heldout_semantic_access=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);torch.set_num_threads(1);start=monotonic();online_queries=0;optimized_queries=reference_queries=0;completed=[]
    prior_profile=sys.getprofile();codes={ExactOpportunity.calculate.__code__,JointOpportunity.calculate.__code__}
    def profile(frame,event,arg):
        nonlocal online_queries
        if event=='call' and frame.f_code in codes:online_queries+=1
    try:
        scenarios=read(PARENT/'new_development_scenarios.json')
        with np.load(PARENT/'initial_diagnostic_parameters_and_gradients.npz',allow_pickle=False) as handle:arrays={k:handle[k].copy() for k in handle.files}
        reviewed,ph,vh=review_parent(arrays,scenarios);write_at(OUT,'independent_parent_lineage_review.json',reviewed)
        policy=Policy();value=Value()
        policy.load_state_dict({name:torch.tensor(arrays['initial_policy_'+name]) for name in NAMES})
        value.load_state_dict({name:torch.tensor(arrays['initial_value_'+name]) for name in NAMES})
        assert fingerprint(policy)==ph and fingerprint(value)==vh
        model=load_model_config(require_verified_gates=False);optimized=ExactOpportunity(model);reference=JointOpportunity(model)
        all_rows=[]
        for index,scenario in enumerate(scenarios):
            if monotonic()-start>180:raise TimeoutError('public capture clock')
            cell='relation_priority_'+scenario['id'];source=read(PARENT/'trajectories'/f'{cell}.json')
            sys.setprofile(profile)
            try:sim,records=collect(scenario,policy,'relation_priority',index)
            finally:sys.setprofile(prior_profile)
            assert online_queries==0 and canonical(sim.transitions.transitions)==canonical(source['transitions'])
            captured=[]
            for row_number,(row,saved) in enumerate(zip(records,source['records'])):
                comparison=dict(features=row['features'],mask=row['mask'],action=row['action'],action_index=row['action_index'],logp=row['logp'],
                    tick=row['ctx'].tick,policy_hash=row['policy_hash'],generation=row['generation'])
                assert canonical(comparison)==canonical(saved)
                o=optimized.calculate(row['obs'],row['ctx']);optimized_queries+=1
                ref=reference.calculate(row['obs'],row['ctx']);reference_queries+=1
                assert all(getattr(o,f)==getattr(ref,f) for f in MATCH)
                view=row['view'];assert o.H==view.H and o.legal_mask==view.h_mask and o.time_masks==view.time_masks
                g=[sum(v.Z*x-(v.Y*u/v.contract.period**2 if v.Y is not None else 0)
                       for v,x,u in zip(row['obs'].flows,dx,du)) for dx,du in zip(o.delta_X,o.delta_U)]
                target,weight,region,gap=label(view,row['ctx'],g)
                legal=[j for j,ok in enumerate(view.mask) if ok];best=max(g[j] for j in legal);opt=[j for j in legal if g[j]==best]
                assert target in opt
                inputs={mode:dict(zip(('features','mask'),encode(model,row['obs'],row['ctx'],view,mode=mode))) for mode in MODES}
                inputs=serialize(inputs)
                complete=dict(index=len(all_rows),scenario=scenario['id'],record_index=row_number,
                    observation=serialize(asdict(row['obs'])),context=serialize(asdict(row['ctx'])),safety=serialize(asdict(view)),
                    inputs=inputs,action=row['action'],action_index=row['action_index'],oldlogp=row['logp'],
                    rollout_generation=row['generation'],rollout_policy_hash=ph,value_anchor_hash=vh,
                    target=target,optimal_actions=opt,weight=weight,region=region,gap=str(gap),guidance=list(map(str,g)),
                    delta_X=serialize(o.delta_X),delta_U=serialize(o.delta_U),independent_exact_reference_passed=True,
                    parent_batch_path=(PARENT/'batches'/f'{cell}.json').relative_to(ROOT).as_posix())
                captured.append(complete);all_rows.append(complete)
            assert len(records)==len(source['records'])==32
            write_at(OUT,'public_states/'+scenario['id']+'.json',captured)
            completed.append(dict(scenario=scenario['id'],states=32,all_numerical_records_and_transitions_reproduced=True))
        assert len(all_rows)==optimized_queries==reference_queries==96
        write_at(OUT,'teacher_development_rows.json',all_rows)
        analysis=dict(complete_trajectories=3,unique_development_states=96,prior_numeric_states_independently_reviewed=288,
            prior_batches_independently_reviewed=9,online_exact_queries_profiled=online_queries,
            optimized_offline_queries=optimized_queries,reference_offline_queries=reference_queries,
            full_public_observation_context_safety_permanently_archived=True,all_three_input_views_archived=True,
            counters=COUNTS,new_environment_rollouts=3,new_joint_parameter_positions=0,new_autograd_calls=0,
            new_optimizer_steps=0,new_solver_calls=0,new_adoptions=0,new_training=0,
            mixed_A_B_business_scope=True,teacher_data_classification='used development only',
            true_online_initial_lineage_verified=True,lineage_after_actual_adoption_verified=False,
            current_constructor_has_hardcoded_2305_columns=True,new_2433_safe_update_interface_integrated=False,
            G8_original=False,G8_claims_closure=True,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file());assert size<128*1024**2
        write_at(OUT,'decision.json',dict(passed=True,status='FULL_PUBLIC_STATE_AND_INITIAL_ONLINE_LINEAGE_CAPTURED',
            completed_trajectories=3,states=96,independent_parent_batches=9,new_training_authorized_by_this_result=False,G8_original=False,output_bytes=size))
        verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),completed=completed,online_queries=online_queries,
        optimized_queries=optimized_queries,reference_queries=reference_queries,counters=COUNTS));raise
    finally:sys.setprofile(prior_profile);seal(OUT,entry)


if __name__=='__main__':main()
