from pathlib import Path
from time import monotonic
from copy import deepcopy
import hashlib,json,sys
import numpy as np
import torch
from .model import Policy,Value,pack,fingerprint,gradient,COUNTS
from .collector import collect
from .review import gae_series,ce_gradient,value_gradient
from ..stage8c4.common import canonical,encode as serial
from ..stage8c4j.runtime import metrics
from ..stage8c4g.exact import ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.contracts import make_contract
from ...model.config import load_model_config
from rl_training.stage8c4n_learning import labels
from rl_training.stage8c4_runtime import gae
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal

OUT=BASE/'artifacts/g8_online_lineage_admission_v1'
PARENT=BASE/'artifacts/g8_public_relation_coverage_v3'
PROTO=BASE/'docs/G8_ONLINE_LINEAGE_ADMISSION_V1_PROTOCOL.md'
MODES=('original_information','relation_count','relation_priority')


def scenarios():
    model=load_model_config(require_verified_gates=False);horizon=16*model.calendar_period_ticks;out=[]
    for name in ('mixed_periodic','paired_peer_burst','alternating_peer_burst'):
        packets=[];noise={};contracts=[dict(flow_id=fid,contract=kind) for fid,kind in (('A0','A'),('A1','A'),('B0','B'),('B1','B'))]
        for entry in contracts:
            fid=entry['flow_id'];contract=make_contract(fid,entry['contract'])
            for k,base in enumerate(range(0,horizon,contract.period)):
                generation=base-312 if name!='mixed_periodic' and entry['contract']=='A' and k else base
                releases=[(generation,'main')]
                if name!='mixed_periodic' and entry['contract']=='A':
                    if name=='paired_peer_burst' or fid=='A'+str(k%2):releases.append((base+7688,'peer'))
                for generation,role in releases:
                    pid=f'G8-ONLINE-ADMISSION-v1/{name}/{fid}/{k}/{role}'
                    packets.append(dict(packet_id=pid,generation_tick=generation,deadline_duration_ticks=contract.deadline,
                        payload_bytes=contract.payload,flow_id=fid,ue_id=fid))
                    noise[pid]=[int.from_bytes(hashlib.sha256(f'G8-ONLINE-ADMISSION-v1|31001|{pid}|{a}'.encode()).digest()[:8],'big')>=2**64//10 for a in (0,1)]
        out.append(dict(id=name,contracts=contracts,packets=packets,private_TB_outcomes=noise,horizon_ticks=horizon,
                        classification='new development online lineage only'))
    return out


def numerical_hash(row):return hashlib.sha256(canonical({k:row[k] for k in ('features','mask','action_index','logp')})).hexdigest()


def validate(batch,expected):
    for field in ('generation','policy_hash','value_hash','numerical_hashes','actions','oldlogp','advantage','target_value'):
        if batch[field]!=expected[field]:raise ValueError('online source mismatch: '+field)


def independent_costs(sim,records):
    transitions=sim.transitions.transitions;ids=sorted(sim.observer.contracts);time=[sim.observer.contracts[i].has_time for i in ids]
    r=[];z=[];y=[]
    for row,step in zip(records,transitions):
        assert row['ctx'].tick==step['action_tick']
        rr=float(step['on_time_reward']);zz=[0.]*len(ids);yy=[0.]*len(ids)
        for cost in step['vector_costs']:
            assert step['action_tick']<=cost['release_tick']<=step['end_tick']
            index=ids.index(cost['flow_id']);zz[index]+=float(cost['average_channel'])
            if cost['time_channel_mask']:yy[index]+=float(cost['time_normalized'])
            else:assert cost['time_normalized'] is None
        r.append(rr);z.append(zz);y.append(yy)
    return np.array(r),np.array(z),np.array(y),np.array(time)


def main():
    if OUT.exists():raise FileExistsError('single online admission')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    assert read(PARENT/'decision.json')['relation_priority_conflicting_groups']==0
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],registered_trajectories=9,new_training=False,
               old_heldout_semantic_access=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);torch.set_num_threads(1);start=monotonic();results=[];comparisons={};arrays={};samples=[]
    exact_calls=0;prior_profile=sys.getprofile()
    codes={ExactOpportunity.calculate.__code__,JointOpportunity.calculate.__code__}
    def profile(frame,event,arg):
        nonlocal exact_calls
        if event=='call' and frame.f_code in codes:exact_calls+=1
    try:
        ss=scenarios();write_at(OUT,'new_development_scenarios.json',ss)
        first_anchor=None;first_value_anchor=None;first_example=None
        for mode in MODES:
            policy=Policy();value=Value();anchor=fingerprint(policy);vanchor=fingerprint(value)
            assert sum(p.numel() for p in policy.parameters())==2433 and sum(p.numel() for p in value.parameters())==1505
            if first_anchor is None:first_anchor=anchor;first_value_anchor=vanchor
            assert anchor==first_anchor and vanchor==first_value_anchor
            for scenario_index,scenario in enumerate(ss):
                if monotonic()-start>180:raise TimeoutError('online lineage admission clock')
                sys.setprofile(profile)
                try:sim,records=collect(scenario,policy,mode,scenario_index)
                finally:sys.setprofile(prior_profile)
                x,p,m=pack(records);r,z,y,t=labels(sim,records);ir,iz,iy,it=independent_costs(sim,records)
                assert np.array_equal(ir,r.numpy()) and np.array_equal(iz,z.numpy()) and np.array_equal(iy,y.numpy()) and np.array_equal(it,t.numpy())
                signal=r-z.mean(1)
                if t.any():signal-=y[:,t].mean(1)
                with torch.no_grad():oldvalue=value(x,p)
                advantage,target=gae(signal,oldvalue,.99,.95)
                ia,iv=gae_series(signal.numpy(),oldvalue.numpy())
                assert np.max(np.abs(advantage.numpy()-ia))<=1e-10 and np.max(np.abs(target.numpy()-iv))<=1e-10
                normalized=(advantage-advantage.mean())/max(float(advantage.std(unbiased=False)),1e-8)
                independent_normalized=(ia-ia.mean())/max(float(ia.std()),1e-8)
                assert np.max(np.abs(normalized.numpy()-independent_normalized))<=1e-10
                for row in records:
                    sx,sp,sm=pack([row])
                    with torch.no_grad():recomputed=float(policy(sx,sp,sm)[0,:len(row['mask'])].softmax(-1)[row['action_index']].log())
                    assert recomputed==row['logp'] and row['mask'][row['action_index']] and row['policy_hash']==anchor
                batch=dict(generation=records[0]['generation'],policy_hash=anchor,value_hash=vanchor,
                    numerical_hashes=[numerical_hash(row) for row in records],actions=[row['action_index'] for row in records],
                    oldlogp=[row['logp'] for row in records],advantage=normalized.tolist(),target_value=target.tolist())
                validate(batch,deepcopy(batch));negative=[]
                for field in ('generation','policy_hash','value_hash','numerical_hashes','actions','oldlogp','advantage','target_value'):
                    corrupted=deepcopy(batch)
                    if field in ('generation','policy_hash','value_hash'):corrupted[field]+='wrong'
                    elif field=='numerical_hashes':corrupted[field][0]='wrong'
                    else:corrupted[field][0]+=1
                    try:validate(corrupted,batch)
                    except ValueError:negative.append(field)
                    else:raise AssertionError('corrupted lineage accepted')
                cell=mode+'_'+scenario['id'];write_at(OUT,'batches/'+cell+'.json',batch)
                k=min(16,len(records));logits=policy(x[:k],p[:k],m[:k]);dist=torch.distributions.Categorical(logits=logits)
                actions=torch.tensor(batch['actions'][:k]);oldlogp=torch.tensor(batch['oldlogp'][:k],dtype=torch.float64)
                ratio=(dist.log_prob(actions)-oldlogp).exp();adv=normalized[:k].detach()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()-.01*dist.entropy().mean()
                pg=gradient(loss,policy);vloss=.5*(value(x[:k],p[:k])-target[:k].detach()).square().mean();vg=gradient(vloss,value)
                assert pg.shape==(2433,) and vg.shape==(1505,) and np.isfinite(pg).all() and np.isfinite(vg).all()
                arrays[cell+'_policy_gradient']=pg;arrays[cell+'_value_gradient']=vg
                summary=metrics(sim)
                identity=hashlib.sha256(canonical(dict(actions=[(row['ctx'].tick,row['action']) for row in records],
                    transitions=sim.transitions.transitions,metrics=summary))).hexdigest()
                if scenario['id'] not in comparisons:comparisons[scenario['id']]=identity
                assert identity==comparisons[scenario['id']]
                saved_records=[dict(features=row['features'],mask=row['mask'],action=row['action'],action_index=row['action_index'],
                    logp=row['logp'],tick=row['ctx'].tick,policy_hash=row['policy_hash'],generation=row['generation']) for row in records]
                write_at(OUT,'trajectories/'+cell+'.json',dict(records=saved_records,transitions=serial(sim.transitions.transitions),
                    signal=signal.tolist(),oldvalue=oldvalue.tolist(),advantage=advantage.tolist(),target=target.tolist(),metrics=serial(summary)))
                results.append(dict(cell=cell,states=len(records),nontrivial_states=sum(sum(row['mask'])>1 for row in records),
                    negative_controls=negative,policy_gradient_columns=2433,value_gradient_columns=1505,
                    policy_gradient_norm=float(np.linalg.norm(pg)),value_gradient_norm=float(np.linalg.norm(vg)),
                    initial_actions_and_metrics_matched=True,policy_hash=anchor,value_hash=vanchor,
                    full_FLUSH=True,tail_accounting_tick=sim.tail_accounting_tick,final_tick=sim.now))
                if mode=='relation_priority' and first_example is None:first_example=(records[:16],x[:16],p[:16],m[:16],target[:16].numpy())
                assert fingerprint(policy)==anchor and fingerprint(value)==vanchor
                print(dict(cell=cell,states=len(records),seconds=monotonic()-start),flush=True)
        assert exact_calls==0
        probe_policy=Policy();probe_value=Value()
        with torch.no_grad():
            probe_policy.net[-1].weight.copy_(torch.sin(torch.arange(16,dtype=torch.float64))[None,:]*.03)
            probe_value.net[-1].weight.copy_(torch.cos(torch.arange(16,dtype=torch.float64))[None,:]*.02)
        rows,x,p,m,target=first_example;actions=np.array([r['action_index'] for r in rows])
        ce=torch.nn.functional.cross_entropy(probe_policy(x,p,m),torch.tensor(actions));pg=gradient(ce,probe_policy)
        numpy_pg=ce_gradient(probe_policy,x,p,m,actions)
        vloss=(probe_value(x,p)-torch.tensor(target,dtype=torch.float64)).square().mean();vg=gradient(vloss,probe_value)
        numpy_vg=value_gradient(probe_value,x,p,target)
        assert np.max(np.abs(pg-numpy_pg))<=1e-10 and np.max(np.abs(vg-numpy_vg))<=1e-10
        arrays.update(probe_policy_gradient=pg,probe_policy_numpy_gradient=numpy_pg,
                      probe_value_gradient=vg,probe_value_numpy_gradient=numpy_vg)
        arrays.update({'initial_policy_'+n:q.detach().numpy() for n,q in Policy().state_dict().items()})
        arrays.update({'initial_value_'+n:q.detach().numpy() for n,q in Value().state_dict().items()})
        arrays.update({'diagnostic_policy_'+n:q.detach().numpy() for n,q in probe_policy.state_dict().items()})
        arrays.update({'diagnostic_value_'+n:q.detach().numpy() for n,q in probe_value.state_dict().items()})
        save_at(OUT,'initial_diagnostic_parameters_and_gradients.npz',arrays)
        analysis=dict(trajectories=results,completed_trajectories=9,registered_trajectories=9,
            total_environment_decisions=sum(r['states'] for r in results),exact_queries_actual_profiled=exact_calls,
            same_initial_parameters_and_actions_per_scenario=True,independent_GAE_and_released_cost_checks_passed=True,
            negative_lineage_checks=sum(len(r['negative_controls']) for r in results),
            all_column_policy_gradient_max_abs_error=float(np.max(np.abs(pg-numpy_pg))),
            all_column_value_gradient_max_abs_error=float(np.max(np.abs(vg-numpy_vg))),
            counters=COUNTS,independent_numpy_dense_forwards=2,new_joint_parameter_positions=2,initial_and_nonzero_diagnostic_parameters_archived=True,
            new_optimizer_steps=0,new_solver_calls=0,new_training=0,new_adoptions=0,
            new_environment_rollouts=9,new_development_scenario_families=3,old_heldout_semantic_access=False,
            oldlogp_reanchored_to_different_parameters=False,performance_improvement_verified=False,
            G8_original=False,G8_claims_closure=True,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis)
        output_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file());assert output_bytes<128*1024**2
        assert COUNTS['autograd_calls']==20
        write_at(OUT,'decision.json',dict(passed=True,status='NEW_INTERFACE_TRUE_ONLINE_LINEAGE_ADMISSION_PASSED',
            completed_trajectories=9,full_FLUSH=True,new_training_authorized_by_this_result=False,G8_original=False,output_bytes=output_bytes))
        verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),completed_trajectories=len(results),exact_queries=exact_calls,counters=COUNTS,
            seconds=monotonic()-start));raise
    finally:sys.setprofile(prior_profile);seal(OUT,entry)


if __name__=='__main__':main()
