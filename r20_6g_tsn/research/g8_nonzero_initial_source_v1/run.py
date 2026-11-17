from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from time import monotonic
import sys
import numpy as np
import torch
from .interface import learner,Collector,Origin,forward,subset
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..g8_table_min_constraint_v1.data import pool
from ..g8_relation_table_v1_1.model import pack,fingerprint,COUNTS
from ..g8_table_derivative_v1.review import jacobian as numpy_J
from ..g8_online_lineage_admission_v1.run import independent_costs
from ..g8_online_lineage_admission_v1.review import gae_series
from ..g8_public_state_intervention_v1.run import MATCH,serialize
from ..stage8c4.common import public_scenario
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4g.exact import ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...model.config import load_model_config
from rl_training.stage8c4n_learning import labels
from rl_training.stage8c4_runtime import gae
from ..mainline_behavior_repair_trial_v1.math_core import flat
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest

OUT=BASE/'artifacts/g8_nonzero_initial_source_v1'
PARENT=BASE/'artifacts/g8_table_online_window_v1'
PROTO=BASE/'docs/G8_NONZERO_INITIAL_SOURCE_V1_PROTOCOL.md'

def targets(meta):
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));top=max(g[j] for j in legal)
        m['target']=min((j for j in legal if g[j]==top),key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        sorted_g=sorted((g[j] for j in legal),reverse=True);confident=len(sorted_g)>1 and sorted_g[0]-sorted_g[1]>F(1,20)
        m['weight']=1. if m['critical'] or confident else .1;m['global_index']=i

def independent_gradients(l,b):
    arrays={k:v.detach().numpy() for k,v in l.policy.state_dict().items()};idx=b['idx'];ids=b['ids'];own=subset(b['own'],idx);teacher=subset(b['guard'],ids)
    def derivative(data):return numpy_J(l.policy,arrays,{k:v.numpy() for k,v in data.items()})
    Jo=derivative(own);Jt=derivative(teacher)
    with torch.no_grad():zo=l.policy(own).numpy();zt=l.policy(teacher).numpy()
    def softmax(z,mask):
        answer=np.zeros_like(z)
        for i in range(len(z)):
            legal=mask[i];w=np.exp(z[i,legal]-max(z[i,legal]));answer[i,legal]=w/w.sum()
        return answer
    po=softmax(zo,own['mask'].numpy());pt=softmax(zt,teacher['mask'].numpy());n=len(idx)
    coefficient=np.zeros_like(po)
    for i in range(n):
        pp=po[i];legal=own['mask'][i].numpy();logs=np.zeros(9);logs[legal]=np.log(pp[legal]);entropy=-np.dot(pp,logs)
        action=int(b['action'][idx[i]]);target=int(b['target'][idx[i]])
        coefficient[i]=float(b['adv'][idx[i]])*pp/n;coefficient[i,action]-=float(b['adv'][idx[i]])/n
        coefficient[i]+=l.config['entropy']/n*pp*(logs+entropy)
        guide=pp.copy();guide[target]-=1;coefficient[i]+=float(b['lam'])*.5*float(b['weight'][idx[i]])/n*guide
    teacher_coef=pt.copy()
    for i in range(len(ids)):teacher_coef[i,int(b['dt'][ids[i]])]-=1
    teacher_coef*=b['dw'][ids].numpy()[:,None]*float(b['lam'])*.5/len(ids)
    pg=np.einsum('ba,bak->k',coefficient,Jo)+np.einsum('ba,bak->k',teacher_coef,Jt)
    value_arrays={k:v.detach().numpy() for k,v in l.value.state_dict().items()};VJ=numpy_J(l.value,value_arrays,{k:v.numpy() for k,v in own.items()})
    with torch.no_grad():pred=l.value(own).numpy()
    vg=(2*l.config['value_coef']/n*(pred-b['targetv'][idx].numpy()))@VJ
    return pg,vg

def independent_adam(l,kind,g):
    opt=l.opt if kind=='policy' else l.vopt;group=opt.param_groups[0];norm=np.linalg.norm(g);clipped=g*min(1.,.5/(norm+1e-6));b1,b2=group['betas']
    m=clipped*(1-b1);v=clipped*clipped*(1-b2);delta=(-group['lr']/(1-b1))*m/(np.sqrt(v)/np.sqrt(1-b2)+group['eps'])
    return delta,clipped

def main():
    if OUT.exists():raise FileExistsError('one new table online source admission')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external']);assert read(PARENT/'result.json')['counts']['certified_adoptions']==0 and read(PARENT/'result.json')['executed_batches']==2
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],new_trajectories=1,registered_decisions=32,new_solver_calls=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1);exact_online=0;previous_profile=sys.getprofile()
    def profile(frame,event,arg):
        nonlocal exact_online
        if event=='call' and frame.f_code in (ExactOpportunity.calculate.__code__,JointOpportunity.calculate.__code__):exact_online+=1
    try:
        l=learner();scenario=read(BASE/'artifacts/g8_online_lineage_admission_v1/new_development_scenarios.json')[1];assert scenario['id']=='paired_peer_burst'
        model=load_model_config(require_verified_gates=False);contracts,packets=public_scenario(scenario);sim=LeanReportedSimulator(model,contracts,scenario['private_TB_outcomes'],horizon=scenario['horizon_ticks'])
        sim.scheduler=Collector(sim.observer,model,l);sys.setprofile(profile)
        try:sim.add_trace(packets);sim.run()
        finally:sys.setprofile(previous_profile)
        records=sim.scheduler.records;assert len(records)==32 and sim.transitions.transitions[-1]['terminal'] and sim.tail_accounting_tick>=scenario['horizon_ticks'] and exact_online==0
        guard,meta=pool();optimized=ExactOpportunity(model);reference=JointOpportunity(model);own_meta=[];archive=[]
        for i,r in enumerate(records):
            o=optimized.calculate(r['obs'],r['ctx']);ref=reference.calculate(r['obs'],r['ctx']);assert all(getattr(o,k)==getattr(ref,k) for k in MATCH)
            g=[str(sum(v.Z*x-(v.Y*u/v.contract.period**2 if v.Y is not None else 0) for v,x,u in zip(r['obs'].flows,dx,du))) for dx,du in zip(o.delta_X,o.delta_U)]
            m=dict(mask=list(r['view'].mask),guidance=g,actions=list(r['view'].actions),critical=r['view'].critical,deadlines={p.packet_id:p.deadline_tick for p in r['ctx'].candidates},family='current_table_rollout',source_index=i)
            own_meta.append(m);archive.append(serialize(dict(index=i,observation=asdict(r['obs']),context=asdict(r['ctx']),safety=asdict(r['view']),action_index=r['action_index'],oldlogp=r['logp'],weights=r['weights'].tolist(),policy_hash=r['policy_hash'],generation=r['generation'],guidance=g)))
        own=pack([r['table'] for r in records]);guard={k:torch.cat((v,own[k]),0) for k,v in guard.items()};meta+=own_meta;targets(meta);assert len(meta)==7053
        reward,z,y,time=labels(sim,records);ir,iz,iy,it=independent_costs(sim,records)
        assert np.array_equal(ir,reward.numpy()) and np.array_equal(iz,z.numpy()) and np.array_equal(iy,y.numpy()) and np.array_equal(it,time.numpy())
        signal=reward-z.mean(1)-y[:,time].mean(1)
        with torch.no_grad():oldv=l.value(own);logged=l.policy(own)
        advantage,targetv=gae(signal,oldv,.99,.95);ia,iv=gae_series(signal.numpy(),oldv.numpy());normalized=(advantage-advantage.mean())/max(float(advantage.std(unbiased=False)),1e-8)
        assert np.max(np.abs(targetv.numpy()-iv))<=1e-10 and np.max(np.abs(normalized.numpy()-(ia-ia.mean())/max(float(ia.std()),1e-8)))<=1e-10
        actions=torch.tensor([r['action_index'] for r in records]);oldlogp=torch.tensor([r['logp'] for r in records],dtype=torch.float64)
        recomputed=torch.tensor([float(torch.distributions.Categorical(logits=l.policy({k:v[i:i+1] for k,v in own.items()})[0]).log_prob(actions[i])) for i in range(32)],dtype=torch.float64);assert torch.equal(oldlogp,recomputed)
        assert all(r['policy_hash']==fingerprint(l.policy) and r['generation']==l.generation for r in records)
        b=dict(own=own,guard=guard,action=actions,oldlogp=oldlogp,adv=normalized,targetv=targetv,idx=torch.arange(16),ids=torch.randint(len(meta),(16,),generator=l.rng),
            target=torch.tensor([m['target'] for m in own_meta]),weight=torch.tensor([m['weight'] for m in own_meta],dtype=torch.float64),
            dt=torch.tensor([m['target'] for m in meta]),dw=torch.tensor([m['weight'] for m in meta],dtype=torch.float64),lam=1.,rollout_theta=flat(l.policy),rollout_value=flat(l.value),rollout_generation=l.generation,rollout_policy_hash=fingerprint(l.policy),rollout_value_hash=fingerprint(l.value))
        before=snapshot(l).fingerprint();origin=Origin(l,b,meta);pg,vg=independent_gradients(l,b);checks={}
        for kind,g in [('policy',pg),('value',vg)]:
            actual=origin.packet['gradient' if kind=='policy' else 'value_gradient'].numpy();error=float(np.max(np.abs(actual-g)));assert error<=2e-10
            delta,clipped=independent_adam(l,kind,actual);independent_delta,_=independent_adam(l,kind,g);ad=origin.packet['delta' if kind=='policy' else 'value_delta'].numpy();err=float(np.max(np.abs(delta-ad)));assert err<=2e-12
            checks[kind]=dict(columns=len(g),gradient_error=error,adam_delta_error=err,gradient_norm=float(np.linalg.norm(g)),independent_gradient_delta_sensitivity=float(np.max(np.abs(independent_delta-ad))))
        controls=[]
        def reject(label,change,undo):
            change()
            try:origin.verify()
            except ValueError:controls.append(label)
            else:raise AssertionError('wrong source accepted: '+label)
            finally:undo()
            origin.verify()
        for key in ('oldlogp','adv','targetv','dt'):
            old=b[key][0].clone();reject('changed_'+key,lambda k=key,v=old:b[k].__setitem__(0,v+1),lambda k=key,v=old:b[k].__setitem__(0,v))
        old=b['guard']['packet_base'][0,0,0].clone();reject('changed_complete_packet_table',lambda:b['guard']['packet_base'].__setitem__((0,0,0),old+1),lambda:b['guard']['packet_base'].__setitem__((0,0,0),old))
        generation=l.generation;reject('changed_generation',lambda:setattr(l,'generation',generation+1),lambda:setattr(l,'generation',generation))
        mode=l.policy.mode;reject('changed_policy_information_mode',lambda:setattr(l.policy,'mode','original_information'),lambda:setattr(l.policy,'mode',mode))
        delta=origin.packet['delta'][0].clone();reject('changed_Adam_proposal',lambda:origin.packet['delta'].__setitem__(0,delta+1),lambda:origin.packet['delta'].__setitem__(0,delta))
        rng=l.rng.get_state().clone();reject('changed_batch_rng',lambda:torch.randint(100,(1,),generator=l.rng),lambda:l.rng.set_state(rng))
        parameter=next(l.policy.parameters());reject('changed_optimizer_moment',lambda:l.opt.state.__setitem__(parameter,dict(step=torch.tensor(1.))),lambda:l.opt.state.pop(parameter))
        assert snapshot(l).fingerprint()==before and not l.opt.state and not l.vopt.state
        write_at(OUT,'rollout.json',dict(records=archive,transitions=serialize(sim.transitions.transitions),signal=signal.tolist(),oldvalue=oldv.tolist(),raw_advantage=advantage.tolist(),targetv=targetv.tolist(),full_FLUSH=True,classification='new policy trajectory on reused development scenario'))
        write_at(OUT,'metadata.json',meta);write_at(OUT,'source_anchor.json',dict(token=origin.token,source_hash=origin.source,before_hash=origin.before,policy_hash=origin.policy_hash,value_hash=origin.value_hash,packet_hash=origin.packet_hash,generation=l.generation))
        arrays={**{'own_'+k:v.numpy() for k,v in own.items()},**{'guard_'+k:v.numpy() for k,v in guard.items()},**{k:v.numpy() for k,v in b.items() if isinstance(v,torch.Tensor)}}
        save_at(OUT,'batch.npz',arrays);save_at(OUT,'proposal.npz',{k:v.numpy() for k,v in origin.packet.items() if isinstance(v,torch.Tensor)})
        save_at(OUT,'predicted_moments.npz',{kind+'_'+str(i)+'_'+k:v.numpy() for kind,states in [('policy',origin.packet['states']),('value',origin.packet['value_states'])] for i,s in enumerate(states) for k,v in s.items()})
        geometry=dict(original_radius=float(origin.packet['delta'].norm()),hidden_delta_norm=float(origin.packet['delta'][:-17].norm()),readout_delta_norm=float(origin.packet['delta'][-17:].norm()),nonzero_policy_gradient_columns=int(torch.count_nonzero(origin.packet['gradient'])),zero_window_radius=.003999991316960836)
        write_at(OUT,'geometry.json',geometry)
        analysis=dict(geometry=geometry,decisions=32,new_policy_trajectories=1,public_guard_states=7053,exact_online_O_calls=exact_online,offline_optimized_O=32,offline_reference_O=32,full_FLUSH=True,source_binding_checks=controls,all_parameter_gradient_and_adam_checks=checks,ordinary_autograd_calls=2,forward_counters=COUNTS,
            actual_full_model_sampling=True,inherited_nonzero_diagnostic_point=True,new_evaluated_network_positions=0,initial_generation=0,post_adoption_trajectory_verified=False,parameters_and_Adam_unchanged=True,new_solver_calls=0,new_optimizer_steps=0,new_adoptions=0,independent_calibration=False,full_safe_constructor_integrated=False,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='NONZERO_INITIALIZATION_TRUE_ONLINE_SOURCE_AND_ADAM_GEOMETRY_PASSED',G8_original=False,real_adoption_permission=False))
        assert monotonic()-start<300 and sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<128*1024**2
        verify(entry['bindings'],entry['external']);print(dict(decisions=32,guard_states=7053,geometry=geometry,checks=checks,controls=len(controls),seconds=analysis['execution_seconds']),flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),exact_online=exact_online,seconds=monotonic()-start));raise
    finally:sys.setprofile(previous_profile);seal(OUT,entry)

if __name__=='__main__':main()
