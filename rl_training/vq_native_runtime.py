"""One structured dual-head policy. PPO clipping reused; no new reward.

Fast reward gradients and slow debt-weighted cost gradients have disjoint
parameter paths. Coordinate updates are not a joint trust-region theorem.
"""
import hashlib
import io
import math
import torch
from torch import nn
from torch.distributions import Categorical
from r20_6g_tsn.rl.interfaces import load_rl_config, gae
from .constraint_active_runtime import per_flow_returns


def numerical_config():
    c=dict(load_rl_config());c.update(identity='G8B-VQ-NATIVE-v1',candidate_dim=17,
        cost_dim=39,flow_dim=4,slow_update_epochs=1,slow_gain='(1+sigmoid)/2',
        multiplier='log1p',constraint_discount=1,candidate='B_dual_head')
    return c


def mlp(width,output=None):
    layers=[]
    for _ in range(2):
        layers.extend([nn.Linear(width,128),nn.ReLU(),nn.LayerNorm(128)]);width=128
    if output is not None:layers.append(nn.Linear(width,output))
    return nn.Sequential(*layers)


class NativeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=mlp(17);self.fast_head=nn.Linear(128,1)
        self.idle_head=nn.Linear(135,1);self.reward_critic=mlp(31,1)
        self.slow_head=nn.Linear(128,1);self.cost_critic=mlp(39,4)
        nn.init.zeros_(self.slow_head.weight);nn.init.zeros_(self.slow_head.bias)

    def fast_parameters(self):
        return list(self.encoder.parameters())+list(self.fast_head.parameters())+list(self.idle_head.parameters())+list(self.reward_critic.parameters())

    def slow_parameters(self):return list(self.slow_head.parameters())+list(self.cost_critic.parameters())

    def fast(self,x,features):
        e=self.encoder(x);present=x[:,:,7].unsqueeze(-1)
        pooled=(e*present).sum(1)/present.sum(1).clamp_min(1.)
        idle=self.idle_head(torch.cat([features[:,:7],pooled],-1))
        u=torch.cat([idle,self.fast_head(e).squeeze(-1)],-1)
        return u,e,self.reward_critic(features).squeeze(-1)

    def slow(self,e,z,rho):
        k=(1+self.slow_head(e.detach()).squeeze(-1).sigmoid())/2
        v=k*rho*torch.log1p(z)
        return torch.cat([torch.zeros_like(v[:,:1]),v],-1),k

    @staticmethod
    def distribution(logits,masks):
        if not masks.any(-1).all():raise ValueError('no legal action')
        return Categorical(logits=logits.masked_fill(~masks,float('-inf')))


class NativeRL:
    def __init__(self,*,seed=42):
        self.config=numerical_config();self.seed=seed
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
        self.model=NativeModel().cpu();c=self.config
        self.fast_optimizer=torch.optim.Adam(self.model.fast_parameters(),lr=c['learning_rate'],eps=c['adam_eps'])
        self.slow_optimizer=torch.optim.Adam(self.model.slow_parameters(),lr=c['learning_rate'],eps=c['adam_eps'])
        self.updates=0

    @staticmethod
    def inputs(observations):
        return dict(x=torch.tensor([o.candidate_features for o in observations],dtype=torch.float32),
            features=torch.tensor([o.features for o in observations],dtype=torch.float32),
            masks=torch.tensor([o.action_mask for o in observations],dtype=torch.bool),
            z=torch.tensor([o.raw_signals for o in observations],dtype=torch.float32),
            rho=torch.tensor([o.repayability for o in observations],dtype=torch.float32),
            costs=torch.tensor([o.cost_features for o in observations],dtype=torch.float32))

    def forward(self,observations):
        b=self.inputs(observations)
        if not torch.isfinite(b['z']).all() or (b['z']<0).any():raise ValueError('invalid debt')
        u,e,value=self.model.fast(b['x'],b['features']);v,k=self.model.slow(e,b['z'],b['rho'])
        return self.model.distribution(u+v,b['masks']),value,dict(u=u,e=e,v=v,k=k,cost_values=self.model.cost_critic(b['costs']))

    def probabilities(self,observation):
        with torch.no_grad():return tuple(self.forward([observation])[0].probs[0].tolist())

    def act(self,observation,*,deterministic=False):
        with torch.no_grad():
            dist,value,aux=self.forward([observation])
            action=dist.logits.argmax(-1) if deterministic else dist.sample()
            return int(action.item()),float(dist.log_prob(action).item()),float(value.item()),{
                key:val[0].tolist() for key,val in aux.items()}

    def parameter_digest(self):
        h=hashlib.sha256()
        for name,tensor in sorted(self.model.state_dict().items()):
            h.update(name.encode());h.update(tensor.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def update(self,tr):
        if not tr or not tr[-1]['terminated']:raise ValueError('full drained trajectory required')
        c=self.config;b=self.inputs([r['observation'] for r in tr]);n=len(tr)
        a=torch.tensor([r['action'] for r in tr],dtype=torch.long)
        if not b['masks'][torch.arange(n),a].all():raise ValueError('masked replay action')
        oldlp=torch.tensor([r['log_prob'] for r in tr],dtype=torch.float32)
        oldv=torch.tensor([r['aux']['v'] for r in tr],dtype=torch.float32)
        oldu=torch.tensor([r['aux']['u'] for r in tr],dtype=torch.float32)
        olde=torch.tensor([r['aux']['e'] for r in tr],dtype=torch.float32)
        oldcost=torch.tensor([r['aux']['cost_values'] for r in tr],dtype=torch.float32)
        adv,returns=gae([r['reward'] for r in tr],[r['value'] for r in tr],[r['terminated'] for r in tr],
            c['gamma'],c['gae_lambda'],bootstrap_value=0.)
        rawadv=torch.tensor(adv,dtype=torch.float32);scale=rawadv.std(unbiased=False).clamp_min(1e-8)
        rewardadv=(rawadv-rawadv.mean())/scale;target=torch.tensor(returns,dtype=torch.float32)
        flowret=per_flow_returns(tr)
        flowtargets=torch.tensor([[rr.get(f,0.) for f in r['observation'].flow_order]+[0.]*(4-len(r['observation'].flow_order))
            for r,rr in zip(tr,flowret)],dtype=torch.float32)
        weights=torch.tensor([[r['weights'].get(f,0.) for f in r['observation'].flow_order]+[0.]*(4-len(r['observation'].flow_order))
            for r in tr],dtype=torch.float32)
        costadv=(weights*(flowtargets-oldcost)).sum(-1)/scale;logs=[]
        for branch,epochs in [('fast',c['update_epochs']),('slow',c['slow_update_epochs'])]:
            for _ in range(epochs):
                indices=torch.randperm(n)
                for start in range(0,n,c['minibatch_size']):
                    j=indices[start:start+c['minibatch_size']]
                    if branch=='fast':
                        u,_,value=self.model.fast(b['x'][j],b['features'][j])
                        dist=self.model.distribution(u+oldv[j],b['masks'][j])
                        ratio=(dist.log_prob(a[j])-oldlp[j]).exp()
                        clip=ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
                        policy=-torch.minimum(ratio*rewardadv[j],clip*rewardadv[j]).mean()
                        vl=(value-target[j]).square().mean();entropy=dist.entropy().mean()
                        loss=policy+c['value_coef']*vl-c['entropy_coef']*entropy
                        opt=self.fast_optimizer;params=self.model.fast_parameters()
                    else:
                        v,_=self.model.slow(olde[j],b['z'][j],b['rho'][j])
                        dist=self.model.distribution(oldu[j]+v,b['masks'][j])
                        ratio=(dist.log_prob(a[j])-oldlp[j]).exp()
                        clip=ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
                        policy=torch.maximum(ratio*costadv[j],clip*costadv[j]).mean()
                        cv=self.model.cost_critic(b['costs'][j]);vl=(cv-flowtargets[j]).square().mean()
                        entropy=dist.entropy().mean();loss=policy+c['value_coef']*vl
                        opt=self.slow_optimizer;params=self.model.slow_parameters()
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite dual-head loss')
                    self.model.zero_grad(set_to_none=True);loss.backward()
                    other=self.model.slow_parameters() if branch=='fast' else self.model.fast_parameters()
                    if any(p.grad is not None for p in other):raise AssertionError('cross-branch gradient leakage')
                    if branch=='slow':
                        norms=[nn.utils.clip_grad_norm_(self.model.slow_head.parameters(),c['max_grad_norm']),
                               nn.utils.clip_grad_norm_(self.model.cost_critic.parameters(),c['max_grad_norm'])]
                    else:norms=[nn.utils.clip_grad_norm_(params,c['max_grad_norm'])]
                    if not all(torch.isfinite(norm) for norm in norms):raise FloatingPointError('nonfinite gradient')
                    opt.step();self.updates+=1
                    row=dict(branch=branch,loss=float(loss.detach()),policy_loss=float(policy.detach()),
                        value_loss=float(vl.detach()),entropy=float(entropy.detach()),gradient_norm=max(float(v) for v in norms),
                        update=self.updates,reward_scale=float(scale),cost_advantage_sd=float(costadv.std(unbiased=False)),
                        max_abs_cost_advantage=float(costadv.abs().max()))
                    if not all(math.isfinite(v) for k,v in row.items() if k!='branch'):raise FloatingPointError('nonfinite log')
                    logs.append(row)
        return logs

    def save(self,path,bindings):
        p=dict(format='G8B-VQ-NATIVE-v1',config=self.config,seed=self.seed,model=self.model.state_dict(),
            fast_optimizer=self.fast_optimizer.state_dict(),slow_optimizer=self.slow_optimizer.state_dict(),
            rng=torch.get_rng_state(),updates=self.updates,bindings=bindings,checkpoint_selection='last_not_best')
        buffer=io.BytesIO();torch.save(p,buffer);data=buffer.getvalue()
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls,path,*,expected_bindings):
        p=torch.load(path,map_location='cpu',weights_only=True)
        if p['format']!='G8B-VQ-NATIVE-v1' or p['config']!=numerical_config() or p['bindings']!=expected_bindings:
            raise ValueError('foreign/stale checkpoint')
        obj=cls(seed=p['seed']);obj.model.load_state_dict(p['model']);obj.updates=p['updates']
        obj.fast_optimizer.load_state_dict(p['fast_optimizer']);obj.slow_optimizer.load_state_dict(p['slow_optimizer'])
        torch.set_rng_state(p['rng']);return obj


def parameter_path_check(actor):
    fast={id(p) for p in actor.model.fast_parameters()};slow={id(p) for p in actor.model.slow_parameters()}
    return not fast&slow and len(fast|slow)==len(list(actor.model.parameters()))


def permutation_observation(o,order):
    from dataclasses import replace
    return replace(o,candidate_features=tuple(o.candidate_features[j] for j in order),
        candidate_flows=tuple(o.candidate_flows[j] for j in order),
        raw_signals=tuple(o.raw_signals[j] for j in order),repayability=tuple(o.repayability[j] for j in order),
        action_mask=(o.action_mask[0],)+tuple(o.action_mask[j+1] for j in order))
