"""Successor training side; frozen 3C actor and event physics are not edited.

Actual released labels are targets, never online features. Vector channels stay
separate through value prediction, GAE, diagnostics and Lagrangian surrogates.
"""
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
import torch
from torch import nn
from .stage8c3c_actor import StructuredActor, parameter_hash


def finite_stats(x):
    x=torch.as_tensor(x,dtype=torch.float64).detach().flatten()
    if not x.numel():return dict(n=0,mean=None,std=None,min=None,max=None)
    return dict(n=x.numel(),mean=float(x.mean()),std=float(x.std(unbiased=False)),
                min=float(x.min()),max=float(x.max()),positive=int((x>0).sum()),
                negative=int((x<0).sum()),finite=bool(torch.isfinite(x).all()))


def explained_variance(target,prediction):
    target=torch.as_tensor(target,dtype=torch.float64).flatten()
    prediction=torch.as_tensor(prediction,dtype=torch.float64).flatten()
    var=float(target.var(unbiased=False))
    return None if var<1e-14 else 1-float((target-prediction).var(unbiased=False))/var


def gae(signal,values,gamma=.9,lam=.95):
    """Decision-step discount, genuine terminal FLUSH, no tail bootstrap."""
    signal=torch.as_tensor(signal,dtype=torch.float64)
    values=torch.as_tensor(values,dtype=torch.float64)
    if signal.shape!=values.shape:raise ValueError('value/target shape mismatch')
    advantage=torch.zeros_like(signal);last=torch.zeros_like(signal[-1])
    for t in range(len(signal)-1,-1,-1):
        next_value=values[t+1] if t+1<len(signal) else torch.zeros_like(values[t])
        delta=signal[t]+gamma*next_value-values[t]
        last=delta+gamma*lam*last;advantage[t]=last
    return advantage,advantage+values


class DevelopmentActor(StructuredActor):
    """A5 uses EXACT frozen forward. Controls are explicit new ablations.

    A2/A4 concatenate the registered information into an unstructured utility
    MLP. Hidden dimensions remain 32/16; parameter counts are disclosed. They
    are not relabelled historic PPO checkpoints nor perfectly parameter-matched.
    """
    def __init__(self,variant='A5',seed=42,settings=None):
        super().__init__(seed,settings);self.variant=variant
        if variant not in ('A1','A2','A4','A5'):raise ValueError('unregistered variant')
        if variant in ('A2','A4'):
            size=21 if variant=='A2' else 20+8*5
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                self.physical_encoder=nn.Sequential(nn.Linear(size,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh()).double()
                self.utility_head=nn.Linear(16,1).double()
                nn.init.zeros_(self.utility_head.weight);nn.init.zeros_(self.utility_head.bias)

    def forward(self,obs,O,context):
        if self.variant=='A5':return super().forward(obs,O,context)
        # The same frozen public physical feature builder, mask and O.
        start=perf_counter_ns();out=super().forward(obs,O,context) if self.variant=='A1' else None
        if self.variant=='A1':
            out['guidance']=torch.zeros_like(out['utility'])
        else:
            physical=StructuredActor.physical_features(self,obs,O,context)
            q,maskY=self.constraint_encoder(obs);x,u=self.opportunity_encoder(obs,O)
            if self.variant=='A2':
                lookup={p.packet_id:p.flow_id for p in obs.packets};flows={v.contract.flow_id:v for v in obs.flows}
                extra=torch.tensor([[float(flows[lookup[a]].Z) if a!='idle' else 0.] for a in O.action_ids],dtype=torch.float64)
            else:
                if len(obs.flows)>8:raise ValueError('registered control padding exceeded')
                rows=[]
                for ax in range(len(O.action_ids)):
                    row=[]
                    for j,v in enumerate(obs.flows):row += [float(q[j,0]),float(q[j,1]),float(maskY[j]),float(x[ax,j]),float(u[ax,j])]
                    row += [0.]*(5*(8-len(obs.flows)));rows.append(row)
                extra=torch.tensor(rows,dtype=torch.float64)
            embedding=self.physical_encoder(torch.cat((physical,extra),dim=1))
            utility=self.utility_head(embedding).squeeze(-1)
            out=dict(physical=physical,embedding=embedding,constraint=q,opportunity_X=x,opportunity_U=u,
                     contributions=x*q[:,0]-u*q[:,1]*maskY,utility=utility,
                     guidance=torch.zeros_like(utility),action_mask=torch.tensor(O.legal_mask,dtype=torch.bool))
        out['scores']=out['utility']+out['guidance']
        out['logits']=out['scores'].masked_fill(~out['action_mask'],-torch.inf)
        out['probabilities']=torch.softmax(out['logits'],0);out['elapsed_ns']=perf_counter_ns()-start
        if not torch.isfinite(out['probabilities']).all():raise ValueError('nonfinite ablation forward')
        return out


def critic_features(obs,O,context):
    """Per-flow features made solely from the actor's immutable public view.

    independent encoder: pooled physical20, Z, Y/T, A mask, epsilon,
    period/ms, average joint deltaX, average deltaU/T = 27 features.
    """
    neutral=StructuredActor.physical_features
    class PublicFeatureBuilder:
        settings={'ticks_per_ms':30720,'receiver_cycle_ticks':3840}
    physical=neutral(PublicFeatureBuilder(),obs,O,context)
    pooled=physical.mean(0).tolist()
    rows=[]
    for j,v in enumerate(obs.flows):
        rows.append(pooled+[float(v.Z),float(v.Y/v.contract.period) if v.contract.has_time else 0.,
                    float(v.contract.has_time),float(v.contract.epsilon),v.contract.period/30720,
                    sum(float(r[j]) for r in O.delta_X)/len(O.action_ids),
                    sum(float(r[j]/v.contract.period) for r in O.delta_U)/len(O.action_ids)])
    return torch.tensor(rows,dtype=torch.float64),torch.tensor([v.contract.has_time for v in obs.flows],dtype=torch.bool)


class VectorCritic(nn.Module):
    def __init__(self,seed=42):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed+8104)
            self.encoder=nn.Sequential(nn.Linear(27,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh()).double()
            self.reward_value=nn.Linear(16,1).double()
            self.average_value=nn.Linear(16,1).double()
            self.availability_value=nn.Linear(16,1).double()
            for head in (self.reward_value,self.average_value,self.availability_value):
                nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    def forward(self,obs,O,context):
        features,mask=critic_features(obs,O,context);embedding=self.encoder(features)
        return dict(reward=self.reward_value(embedding.mean(0)).squeeze(),
                    average=self.average_value(embedding).squeeze(-1),
                    availability=self.availability_value(embedding).squeeze(-1)*mask,
                    time_mask=mask,features=features)


class CollectionProxy:
    """Capture only already-public observations, not executor outcomes."""
    def __init__(self,actor,critic):self.actor=actor;self.critic=critic;self.records=[]
    def __call__(self,obs,O,context):
        with torch.no_grad():out=self.actor(obs,O,context);value=self.critic(obs,O,context)
        self.records.append(dict(obs=obs,O=O,context=context,out=out,value=value))
        return out
    def action(self,out,O,greedy=False):
        action=self.actor.action(out,O,greedy=greedy);row=self.records[-1]
        row['action']=action;row['action_index']=O.action_ids.index(action)
        row['old_logp']=float(out['probabilities'][row['action_index']].log())
        return action


def vector_labels(sim,records):
    steps=sim.transitions.transitions
    if len(steps)!=len(records) or not steps[-1]['terminal']:raise ValueError('unflushed or missing decisions')
    flows=tuple(v.contract.flow_id for v in records[0]['obs'].flows);index={f:i for i,f in enumerate(flows)}
    n=len(steps);r=torch.tensor([s['on_time_reward'] for s in steps],dtype=torch.float64)
    z=torch.zeros((n,len(flows)),dtype=torch.float64);y=torch.zeros_like(z)
    seen=set();mask=records[0]['value']['time_mask']
    for t,(step,row) in enumerate(zip(steps,records)):
        if step['action_tick']!=row['context'].tick:raise ValueError('decision clock mismatch')
        for c in step['vector_costs']:
            if not step['action_tick']<=c['release_tick']<=step['end_tick']:raise ValueError('future/pre-action cost')
            key=(c['flow_id'],c['release_tick'])
            if key in seen:raise ValueError('duplicated cost')
            seen.add(key);j=index[c['flow_id']];z[t,j]+=float(c['average_channel'])
            if c['time_channel_mask']:y[t,j]+=float(c['time_normalized'])
            elif c['time_normalized'] is not None:raise ValueError('Class B fake time label')
    if len(seen)+len(sim.transitions.prelude)!=len(sim.observer.cost_ledger):raise ValueError('lost prelude/tail cost')
    if (y[:,~mask]!=0).any():raise ValueError('Class B cost not masked')
    if int(r.sum())!=sum(p.on_time for p in sim.packets.values()):raise ValueError('reward/metrics mismatch')
    return r,z,y,mask


def gradients(module):
    result={}
    for name,p in module.named_parameters():
        if p.grad is None:result[name]=dict(norm=0.,zero_fraction=1.,finite=True,absent=True)
        else:result[name]=dict(norm=float(p.grad.norm()),zero_fraction=float((p.grad==0).double().mean()),
                              finite=bool(torch.isfinite(p.grad).all()),absent=False)
    return result


class VectorLearner:
    def __init__(self,variant,seed,plan):
        self.actor=DevelopmentActor(variant,seed);self.critic=VectorCritic(seed)
        self.plan=plan;self.variant=variant;self.seed=seed
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=plan['learning_rate'],eps=plan['adam_eps'])
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=plan['learning_rate'],eps=plan['adam_eps'])
        self.optimizer_multipliers={} # separate from business Z/Y; persistent across six independent business episodes
        self.batch_generator=torch.Generator().manual_seed(seed+8404);self.steps=0

    def update(self,sim,records):
        r,z,y,mask=vector_labels(sim,records);n=len(records)
        vr=torch.stack([p['value']['reward'] for p in records]);vz=torch.stack([p['value']['average'] for p in records]);vy=torch.stack([p['value']['availability'] for p in records])
        ar,tr=gae(r,vr,self.plan['gamma'],self.plan['gae_lambda'])
        az,tz=gae(z,vz,self.plan['gamma'],self.plan['gae_lambda'])
        ay,ty=gae(y,vy,self.plan['gamma'],self.plan['gae_lambda'])
        flows=[v.contract.flow_id for v in records[0]['obs'].flows]
        for f in flows:self.optimizer_multipliers.setdefault(f,[0.,0.])
        multipliers=torch.tensor([self.optimizer_multipliers[f] for f in flows],dtype=torch.float64)
        # One common reward-advantage scale, never standardize tiny time costs to unit variance.
        reward_std=float(ar.std(unbiased=False));scale=reward_std if reward_std>1e-8 else 1.
        ar=(ar-ar.mean())/scale;az=(az-az.mean(0))/scale;ay=(ay-ay.mean(0))/scale
        losses=[];gradlog=[];before_actor=parameter_hash(self.actor)
        actor_before={k:v.detach().clone() for k,v in self.actor.named_parameters()}
        critic_before={k:v.detach().clone() for k,v in self.critic.named_parameters()}
        start=perf_counter_ns()
        for epoch in range(self.plan['update_epochs']):
            order=torch.randperm(n,generator=self.batch_generator).tolist()
            for offset in range(0,n,self.plan['minibatch_size']):
                ids=order[offset:offset+self.plan['minibatch_size']]
                reward_terms=[];average_terms=[];time_terms=[];entropies=[];critic_terms=[]
                for t in ids:
                    row=records[t];out=self.actor(row['obs'],row['O'],row['context'])
                    distribution=torch.distributions.Categorical(logits=out['logits'])
                    ratio=(distribution.log_prob(torch.tensor(row['action_index']))-row['old_logp']).exp()
                    clipped=ratio.clamp(1-self.plan['clip_epsilon'],1+self.plan['clip_epsilon'])
                    reward_terms.append(-torch.minimum(ratio*ar[t],clipped*ar[t]))
                    average_terms.append((multipliers[:,0]*torch.maximum(ratio*az[t],clipped*az[t])).mean())
                    time_terms.append((multipliers[mask,1]*torch.maximum(ratio*ay[t,mask],clipped*ay[t,mask])).mean() if mask.any() else ratio*0)
                    entropies.append(distribution.entropy())
                    v=self.critic(row['obs'],row['O'],row['context'])
                    critic_terms.append((v['reward']-tr[t]).square()+(v['average']-tz[t]).square().mean()+
                        ((v['availability'][mask]-ty[t,mask]).square().mean() if mask.any() else v['reward']*0))
                rr=torch.stack(reward_terms).mean();zz=torch.stack(average_terms).mean();yy=torch.stack(time_terms).mean()
                entropy=torch.stack(entropies).mean();policy=rr+zz+yy-self.plan['entropy_coef']*entropy
                value=self.plan['value_coef']*torch.stack(critic_terms).mean()
                self.actor_optimizer.zero_grad();self.critic_optimizer.zero_grad();policy.backward();value.backward()
                ag=gradients(self.actor);cg=gradients(self.critic)
                if not all(d['finite'] for d in list(ag.values())+list(cg.values())):raise FloatingPointError('nonfinite training gradient')
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(),self.plan['max_grad_norm'])
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(),self.plan['max_grad_norm'])
                self.actor_optimizer.step();self.critic_optimizer.step();self.steps+=1
                losses.append(dict(epoch=epoch,reward_policy=float(rr.detach()),average_policy=float(zz.detach()),
                    time_policy=float(yy.detach()),entropy=float(entropy.detach()),value_loss=float(value.detach())))
                gradlog.append(dict(epoch=epoch,actor=ag,critic=cg))
        with torch.no_grad():new=[self.critic(p['obs'],p['O'],p['context']) for p in records]
        diagnostics={}
        for channel,target,old,pred in (('reward',tr,vr,torch.stack([v['reward'] for v in new])),
                     ('average',tz,vz,torch.stack([v['average'] for v in new])),
                     ('availability',ty[:,mask],vy[:,mask],torch.stack([v['availability'] for v in new])[:,mask])):
            diagnostics[channel]=dict(target=finite_stats(target),EV_before=explained_variance(target,old),
                EV_after=explained_variance(target,pred),TD_residual_before=finite_stats(target-old),
                TD_residual_after=finite_stats(target-pred),MSE_before=float((target-old).square().mean()) if target.numel() else None,
                MSE_after=float((target-pred).square().mean()) if target.numel() else None,
                evaluation_scope='in-sample fixed GAE targets; not independent critic generalization')
        before_price=dict((f,list(self.optimizer_multipliers[f])) for f in flows)
        # Post-outcome projected dual ascent. Same registered .001 step, no search.
        for f in flows:
            contract=sim.observer.contracts[f];ledger=[p for p in sim.observer.cost_ledger if p['flow_id']==f]
            totals=sim.observer._flows[f];g_avg=sum(float(p['average_channel']) for p in ledger)/max(1,totals['N'])
            price=self.optimizer_multipliers[f];price[0]=max(0.,price[0]+self.plan['learning_rate']*g_avg)
            if contract.has_time:
                g_time=sum(float(p['time_channel']) for p in ledger)/sim.tail_accounting_tick
                price[1]=max(0.,price[1]+self.plan['learning_rate']*g_time)
        changes=lambda module,old:{k:float((p.detach()-old[k]).norm()) for k,p in module.named_parameters()}
        return dict(losses=losses,gradients=gradlog,critics=diagnostics,advantage=dict(reward=finite_stats(ar),average=finite_stats(az),availability=finite_stats(ay[:,mask])),
            optimizer_multipliers_before=before_price,optimizer_multipliers_after={f:list(self.optimizer_multipliers[f]) for f in flows},
            actor_parameter_delta=changes(self.actor,actor_before),critic_parameter_delta=changes(self.critic,critic_before),
            actor_hash_before=before_actor,actor_hash_after=parameter_hash(self.actor),update_ns=perf_counter_ns()-start,
            cost_labels=dict(average=finite_stats(z),availability=finite_stats(y[:,mask]),
                true_unavailability_ticks=sum(v['U'] for v in sim.observer._flows.values()),
                nonzero_time_batches=int((y[:,mask]>0).any(1).sum()) if mask.any() else 0))

    def save(self,path):
        path=Path(path)
        if path.exists():raise FileExistsError(path)
        torch.save(dict(schema='structured-vector-development-v1',variant=self.variant,seed=self.seed,plan=self.plan,
                        actor=self.actor.state_dict(),critic=self.critic.state_dict(),actor_rng=self.actor.generator.get_state(),
                        batch_rng=self.batch_generator.get_state(),actor_optimizer=self.actor_optimizer.state_dict(),
                        critic_optimizer=self.critic_optimizer.state_dict(),optimizer_multipliers=self.optimizer_multipliers,
                        optimizer_steps=self.steps,actor_hash=parameter_hash(self.actor),critic_hash=parameter_hash(self.critic)),path)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    @classmethod
    def load(cls,path):
        raw=torch.load(path,map_location='cpu',weights_only=False)
        if raw['schema']!='structured-vector-development-v1':raise ValueError('checkpoint schema mismatch')
        learner=cls(raw['variant'],raw['seed'],raw['plan'])
        learner.actor.load_state_dict(raw['actor']);learner.critic.load_state_dict(raw['critic'])
        learner.actor.generator.set_state(raw['actor_rng']);learner.batch_generator.set_state(raw['batch_rng'])
        learner.actor_optimizer.load_state_dict(raw['actor_optimizer']);learner.critic_optimizer.load_state_dict(raw['critic_optimizer'])
        learner.optimizer_multipliers=raw['optimizer_multipliers'];learner.steps=raw['optimizer_steps']
        if parameter_hash(learner.actor)!=raw['actor_hash'] or parameter_hash(learner.critic)!=raw['critic_hash']:raise ValueError('checkpoint hash mismatch')
        return learner
