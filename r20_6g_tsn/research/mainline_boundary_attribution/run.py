import sys
import time
import subprocess
import gzip
import pickle
from datetime import datetime,timezone
from .common import *


def sampler(variant,seed,cp,data,torch):
    c=read(REPO/read(CONFIG)['source_config']);g=torch.Generator().manual_seed(seed+840400)
    first=None;steps=0;verified=[]
    for episode in range(c['episodes']):
        sid=c['train'][episode%3]
        n=len(data['perconfig'][sid]) if variant=='B5' else read(OLD/f'{variant}/seed{seed}/trajectory{episode+1}.json')['structure']['decisions']
        for epoch in range(c['epochs']):
            before=g.get_state().clone();order=torch.randperm(n,generator=g)
            for start in range(0,n,c['minibatch']):
                idx=order[start:start+c['minibatch']];k=len(idx)
                ids=torch.randint(len(data['demos']),(k,),generator=g)
                second=torch.randint(len(data['demos']),(k,),generator=g) if variant=='B5' else None
                if episode==cp and epoch==0 and start==0:
                    saved=torch.load(OLD/f'{variant}/seed{seed}/checkpoint{cp}.pt',map_location='cpu',weights_only=False)
                    assert torch.equal(before,saved['rng'])
                    first=dict(idx=idx,ids=ids,second=second,after=g.get_state().clone(),before=before)
                steps+=1
        if episode+1 in (3,6):
            saved=torch.load(OLD/f'{variant}/seed{seed}/checkpoint{episode+1}.pt',map_location='cpu',weights_only=False)
            assert torch.equal(g.get_state(),saved['rng']) and saved['optimizer_steps']==steps
            verified.append(episode+1)
    assert first is not None and steps==240
    first['verified']=verified
    return first


def vector_state(z,torch):
    before=[];m=[];v=[];names=[]
    for name,p in z.policy.named_parameters():
        state=z.opt.state.get(p,{})
        assert not state or int(state['step'])==z.optimizer_steps
        before.append(p.detach().reshape(-1));m.append(state.get('exp_avg',torch.zeros_like(p)).reshape(-1))
        v.append(state.get('exp_avg_sq',torch.zeros_like(p)).reshape(-1));names.append((name,list(p.shape),p.numel()))
    return torch.cat(before),torch.cat(m),torch.cat(v),names


def calculate(z,b,variant,c,theta=None):
    from rl_training.stage8c4n_learning import torch,ce
    if theta is None:forward=z.policy
    else:
        named={};offset=0
        for name,p in z.policy.named_parameters():
            named[name]=theta[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel()
        forward=lambda x,p,m:torch.func.functional_call(z.policy,named,(x,p,m))
    i=b['idx'];d=b['ids']
    # Masked padding is -inf; use a finite zero connected to the graph.
    logits=forward(b['dx'][d],b['dp'][d],b['dm'][d]);zero=logits[torch.isfinite(logits)].sum()*0
    sa=ce(logits,b['dt'][d],b['dw'][d]);pol=own=sb=zero
    if variant=='B5':
        s=b['second'];sb=ce(forward(b['dx'][s],b['dp'][s],b['dm'][s]),b['dt'][s],b['dw'][s])
        total=.5*(sa+sb)
    else:
        logits=forward(b['x'][i],b['p'][i],b['mask'][i])
        own=ce(logits,b['t'][i],b['w'][i])
        if variant=='B4':
            dist=torch.distributions.Categorical(logits=logits)
            ratio=(dist.log_prob(b['action'][i])-b['oldlogp'][i]).exp()
            clipped=ratio.clamp(1-c['clip'],1+c['clip'])
            pol=-torch.minimum(ratio*b['adv'][i],clipped*b['adv'][i]).mean()-c['entropy']*dist.entropy().mean()
            total=pol+b['lam']*.5*(own+sa)
        else:total=.5*(own+sa)
    return dict(ppo=pol,own=own,static_a=sa,static_b=sb,total=total)


def cell(variant,seed,cp):
    assert not integrity()
    from rl_training.stage8c4n_learning import torch,Learner,pack,labels,phash
    from rl_training.stage8c4_runtime import gae
    from ..stage8c4n.runtime import run,annotate,summary
    torch.set_num_threads(read(CONFIG)['threads']);global_rng=torch.random.get_rng_state().clone()
    z=Learner.load(OLD/f'{variant}/seed{seed}/checkpoint{cp}.pt')
    def forbidden(*args,**kwargs):raise AssertionError('Training update forbidden')
    z.update=z.opt.step=z.vopt.step=forbidden
    before_hash=parameter_hash(z,torch);c=z.config;sid=c['train'][cp%3]
    data=torch.load(OLD/'teacher_data.pt',map_location='cpu',weights_only=False)
    assert len(data['demos'])==7680
    dtrows=data['demos'];dx,dp,dm=pack(dtrows)
    b=dict(dx=dx,dp=dp,dm=dm,dt=torch.tensor([r['target'] for r in dtrows]),
           dw=torch.tensor([r['weight'] for r in dtrows],dtype=torch.float64))
    proof=None;steps=[]
    if variant=='B5':records=data['perconfig'][sid]
    else:
        scenario=next(s for s in read(REPO/read(CONFIG)['development_traces']) if s['id']==sid)
        sim,records,elapsed=run(scenario,variant,z,greedy=False);annotate(records,sim.config,variant)
        observed=encode(summary(sim,records,elapsed,audit=False));old=read(OLD/f'{variant}/seed{seed}/trajectory{cp+1}.json')
        fields=('metrics','debt','exploration','structure','structure_thirds','cumulative','state_distribution','state_distribution_thirds',
                'full_FLUSH','action_hash','student_online_exact_calls')
        proof={field:observed[field]==old[field] for field in fields};assert all(proof.values()),proof
        steps=sim.transitions.transitions
        r,zz,yy,tt=labels(sim,records)
        with torch.no_grad():oldv=z.value(*pack(records)[:2])
        signal=r-c['reward_average_cost_weight']*zz.mean(1)
        if tt.any():signal-=c['reward_time_cost_weight']*yy[:,tt].mean(1)
        adv,targetv=gae(signal,oldv,c['gamma'],c['gae_lambda'])
        adv=(adv-adv.mean())/max(float(adv.std(unbiased=False)),1e-8)
        b.update(rewards=r,z=zz,y=yy,time=tt,oldv=oldv,signal=signal,adv=adv,targetv=targetv,
                 action=torch.tensor([r['action_index'] for r in records]),
                 oldlogp=torch.tensor([r['logp'] for r in records],dtype=torch.float64))
    x,p,mask=pack(records);b.update(x=x,p=p,mask=mask,t=torch.tensor([r['target'] for r in records]),
                  w=torch.tensor([r['weight'] for r in records],dtype=torch.float64))
    sam=sampler(variant,seed,cp,data,torch)
    # Direct checkpoint RNG sampling independently agrees with full historical sampler.
    gen=torch.Generator();gen.set_state(z.rng.get_state());order=torch.randperm(len(records),generator=gen)
    idx=order[:c['minibatch']];ids=torch.randint(len(dtrows),(len(idx),),generator=gen)
    second=torch.randint(len(dtrows),(len(idx),),generator=gen) if variant=='B5' else None
    assert torch.equal(idx,sam['idx']) and torch.equal(ids,sam['ids']) and torch.equal(gen.get_state(),sam['after'])
    if second is not None:assert torch.equal(second,sam['second'])
    b.update(idx=idx,ids=ids,second=second,lam=c['guide_schedule']['start']+
             (c['guide_schedule']['end']-c['guide_schedule']['start'])*cp/(c['episodes']-1))
    train=read(OLD/f'{variant}/seed{seed}/training.json')[cp]
    assert phash(z.policy)==train['update']['policy_hash_before'] and z.optimizer_steps==cp*40
    losses=calculate(z,b,variant,c);params=tuple(z.policy.parameters())
    gradients={k:flatten_grads(v,params,torch) for k,v in losses.items()}
    expected=gradients['ppo']+b['lam']*.5*(gradients['own']+gradients['static_a']) if variant=='B4' else (
        .5*(gradients['static_a']+gradients['static_b']) if variant=='B5' else .5*(gradients['own']+gradients['static_a']))
    assert torch.allclose(expected,gradients['total'],atol=1e-10,rtol=1e-8)
    theta,m,v,layout=vector_state(z,torch);norm=float(gradients['total'].norm())
    scale=min(1.,c['max_grad_norm']/(norm+1e-6));g=gradients['total']*scale
    group=z.opt.param_groups[0];assert group['weight_decay']==0 and not group['amsgrad']
    beta1,beta2=group['betas'];step=z.optimizer_steps+1
    nm=m.clone().lerp_(g,1-beta1);nv=v.clone().mul_(beta2).addcmul_(g,g,value=1-beta2)
    delta=torch.zeros_like(nm).addcdiv_(nm,nv.sqrt()/(1-beta2**step)**.5+group['eps'],value=-group['lr']/(1-beta1**step))
    assert scale==1. and norm<=train['update']['max_unclipped_gradient_norm']+1e-10
    with torch.no_grad():after=calculate(z,b,variant,c,theta+delta)
    meta=[]
    for config in data['perconfig']:
        meta.extend(read(ROOT/f'artifacts/innovation_behavior_risk/metadata/{config.split("/")[-1]}.json')['rows'])
    assert len(meta)==7680
    with torch.no_grad():
        logits_before=z.policy(dx,dp,dm).numpy()
        named={};offset=0
        for name,par in z.policy.named_parameters():
            named[name]=(theta+delta)[offset:offset+par.numel()].reshape(par.shape);offset+=par.numel()
        logits_after=torch.func.functional_call(z.policy,named,(dx,dp,dm)).numpy()
    behavior_result=behavior(logits_before,logits_after,meta)
    prefix=f'{variant}_seed{seed}_cp{cp}'
    arrays={k:val.detach().numpy() for k,val in b.items() if isinstance(val,torch.Tensor)}
    arrays.update({f'g_{k}':val.numpy() for k,val in gradients.items()})
    arrays.update(theta_before=theta.numpy(),moment_m_before=m.numpy(),moment_v_before=v.numpy(),
                  moment_m_predicted=nm.numpy(),moment_v_predicted=nv.numpy(),delta_predicted=delta.numpy(),
                  logits_before=logits_before,logits_after=logits_after)
    save(f'bundles/{prefix}.npz',arrays)
    if steps:
        write(f'transitions/{prefix}.json',dict(flowids=sorted(sim.observer.contracts),steps=steps))
        path=OUT/f'public_records/{prefix}.pkl.gz';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as out:
            pickle.dump(records,out,protocol=5)
    guide=b['lam']*.5*(gradients['own']+gradients['static_a']) if variant=='B4' else gradients['total']
    result=dict(variant=variant,seed=seed,checkpoint=cp,original_episode=cp+1,original_update=step,config=sid,
         lambda_guide=b['lam'],trajectory_reconstruction=proof,sampler_checkpoints_verified=sam['verified'],
         trajectory_decisions=len(records) if variant!='B5' else 0,layout=layout,gradient_norm=norm,clip_scale=scale,
         gradient_component_norms={k:float(val.norm()) for k,val in gradients.items()},
         first_order_changes=dict(PPO=float(gradients['ppo'].dot(delta)),weighted_guide=float(guide.dot(delta)),total=float(gradients['total'].dot(delta))),
         finite_objective_before={k:float(val.detach()) for k,val in losses.items()},finite_objective_after={k:float(val) for k,val in after.items()},
         behavior=behavior_result,parameter_state_unchanged=before_hash==parameter_hash(z,torch),
         historical_post_update_parameters_available=False,delta_is_derived_not_recorded=True,
         complete_historical_attribution=False,optimizer_step_calls=0,policy_updates=0)
    assert result['parameter_state_unchanged'] and all(p.grad is None for p in params)
    assert torch.equal(global_rng,torch.random.get_rng_state()) and not integrity()
    write(f'cells/{prefix}.json',result)
    print(prefix,'restored gradient',norm,'static actions changed',behavior_result['all']['changed'],flush=True)


def freeze():
    if OUT.exists():raise FileExistsError('Existing attempt; use review --verify')
    c=read(CONFIG);e=read(ROOT/'artifacts/g8_claims_adjudication/evidence_manifest.json')
    bindings={**e['files'],**e['source_and_input_bindings']};external=e['external_runtime_bindings']
    assert not [n for n,h in bindings.items() if sha(REPO/n)!=h]
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,ROOT/'configs/mainline_update_observation_v1.json']
    paths.extend([ROOT/'artifacts/mainline_update_observation_v1/evidence_manifest.json',ROOT/'artifacts/innovation_behavior_risk/evidence_manifest.json'])
    bindings.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    write('entry.json',dict(id=c['id'],utc=datetime.now(timezone.utc).isoformat(),bindings=bindings,external=external,
          source_config=read(REPO/c['source_config']),training_permission=False,optimizer_step_calls=0,
          authorization='user requests original real-update attribution; boundary trajectory reconstruction and gradients only'))


def main():
    if '--cell' in sys.argv:
        i=sys.argv.index('--cell');cell(sys.argv[i+1],int(sys.argv[i+2]),int(sys.argv[i+3]));return
    freeze();c=read(CONFIG);begin=time.monotonic()
    for variant in c['variants']:
        for seed in c['seeds']:
            for cp in c['checkpoints']:
                remaining=c['total_seconds']-(time.monotonic()-begin)
                if remaining<=0:raise TimeoutError('Total budget exhausted')
                subprocess.run([sys.executable,'-m',__package__+'.run','--cell',variant,str(seed),str(cp)],
                    check=True,timeout=min(c['seconds_per_cell'],remaining))
    assert not integrity()
    write('execution_complete.json',dict(cells=18,reconstructed_trajectories=12,reconstructed_decisions=30720,
           optimizer_step_calls=0,policy_updates=0,checkpoint_saves=0,certification_numeric_reads=0,
           elapsed_seconds=time.monotonic()-begin,complete=True,original_G8=False))


if __name__=='__main__':main()
