from types import SimpleNamespace
import numpy as np
import torch
from ..g8_relation_table_v1_1.model import Policy,Value,pack,fingerprint
from ..g8_relation_table_v1.encoder import encode
from ..g8_relation_table_v1_2.field_review import fields
from ..g8_table_derivative_v1.math_core import named
from ..stage8c4n.structure import safety
from ..mainline_warm_transfer_v1.common import BASE,read
from ..mainline_behavior_repair_trial_v1.math_core import flat,predict_adam
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ...baselines.base_scheduler import choose

def learner():
    l=SimpleNamespace(policy=Policy(),value=Value(),config=read(BASE/'configs/stage8c4n.json'),variant='B4',generation=0,
        rng=torch.Generator().manual_seed(42+840400),action_rng=torch.Generator().manual_seed(42+840501))
    l.opt=torch.optim.Adam(l.policy.parameters(),lr=l.config['learning_rate'],eps=l.config['adam_eps'])
    l.vopt=torch.optim.Adam(l.value.parameters(),lr=l.config['learning_rate'],eps=l.config['adam_eps']);return l

class Collector:
    name='Full public relation online source';complexity='public table, H and sum messages'
    def __init__(self,observer,model,l):
        self.observer=observer;self.model=model;self.policy=l.policy;self.rng=l.action_rng;self.generation=l.generation;self.anchor=fingerprint(l.policy);self.records=[]
    def select(self,ctx):
        obs=self.observer.refresh(ctx);view=safety(self.model,obs,ctx);table=encode(self.model,obs,ctx,view);fields(self.model,obs,ctx,view,table)
        with torch.no_grad():
            logits=self.policy(pack([table]))[0];prob=logits.softmax(-1);a=int(torch.multinomial(prob,1,generator=self.rng))
            logp=float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(a)))
        assert a<len(view.actions) and view.mask[a]
        self.records.append(dict(obs=obs,ctx=ctx,view=view,table=table,action_index=a,logp=logp,weights=prob.numpy(),policy_hash=self.anchor,generation=self.generation))
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==view.actions[a]),None),self.name)

def subset(data,indices):return {k:v[indices] for k,v in data.items()}

def forward(module,theta,data,block=None):
    if block is None:return torch.func.functional_call(module,named(module,theta),(data,))
    return torch.cat([forward(module,theta,{k:v[first:first+block] for k,v in data.items()}) for first in range(0,len(data['x']),block)])

def weighted_ce(logits,targets,weights):return (torch.nn.functional.cross_entropy(logits,targets,reduction='none')*weights).mean()

def policy_loss(l,b,t):
    ids=b['ids'];idx=b['idx'];teacher=weighted_ce(forward(l.policy,t,subset(b['guard'],ids)),b['dt'][ids],b['dw'][ids])
    z=forward(l.policy,t,subset(b['own'],idx));own=weighted_ce(z,b['target'][idx],b['weight'][idx])
    dist=torch.distributions.Categorical(logits=z);ratio=(dist.log_prob(b['action'][idx])-b['oldlogp'][idx]).exp();adv=b['adv'][idx]
    ppo=-torch.minimum(ratio*adv,ratio.clamp(1-l.config['clip'],1+l.config['clip'])*adv).mean()-l.config['entropy']*dist.entropy().mean()
    return ppo+b['lam']*.5*(own+teacher)

def value_loss(l,b,t):
    pred=forward(l.value,t,subset(b['own'],b['idx']));return l.config['value_coef']*(pred-b['targetv'][b['idx']]).square().mean()

class Origin:
    def __init__(self,l,b,meta):
        self.l=l;self.b=b;self.meta=meta;self.generation=l.generation
        if len(meta)!=len(b['guard']['x']) or [m['global_index'] for m in meta]!=list(range(len(meta))):raise ValueError('full source scope')
        if b['rollout_generation']!=l.generation or b['rollout_policy_hash']!=fingerprint(l.policy) or b['rollout_value_hash']!=fingerprint(l.value):raise ValueError('same-parameter on-policy anchor required')
        self.before=snapshot(l).fingerprint();self.policy_hash=fingerprint(l.policy);self.value_hash=fingerprint(l.value);self.source=digest(dict(batch=b,meta=meta))
        t=flat(l.policy).requires_grad_(True);v=flat(l.value).requires_grad_(True);pl=policy_loss(l,b,t);vl=value_loss(l,b,v)
        pg=torch.autograd.grad(pl,t)[0].detach();vg=torch.autograd.grad(vl,v)[0].detach()
        delta,states,pgn,pc=predict_adam(l.policy,l.opt,pg,.5);vd,vstates,vgn,vc=predict_adam(l.value,l.vopt,vg,.5)
        self.packet=dict(theta=t.detach(),value=v.detach(),gradient=pg,value_gradient=vg,delta=delta,value_delta=vd,states=states,value_states=vstates,
            clipped_gradient=pc,value_clipped_gradient=vc,gradient_norm=pgn,value_gradient_norm=vgn,loss=float(pl.detach()),value_loss=float(vl.detach()),
            rollout_generation=b['rollout_generation'],rollout_policy_hash=b['rollout_policy_hash'],rollout_value_hash=b['rollout_value_hash'],current_generation=l.generation)
        self.packet_hash=digest(self.packet);self.token=digest(dict(before=self.before,source=self.source,packet=self.packet_hash,policy=self.policy_hash,value=self.value_hash));self.verify()
    def verify(self):
        if self.l.generation!=self.generation or fingerprint(self.l.policy)!=self.policy_hash or fingerprint(self.l.value)!=self.value_hash:raise ValueError('stale architecture or parameter generation')
        if snapshot(self.l).fingerprint()!=self.before:raise ValueError('optimizer, RNG, or current learner changed')
        if digest(dict(batch=self.b,meta=self.meta))!=self.source or digest(self.packet)!=self.packet_hash:raise ValueError('source or proposal changed')
