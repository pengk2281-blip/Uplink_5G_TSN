"""Equal-capacity actor/critic and a future explicit PPO update path.

No learner or optimizer is constructed on import. Preflight only constructs
Policy and evaluates immutable historical snapshots under no_grad.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
import time

import numpy as np
import torch
from torch import nn

from .data import spec, shared_forecast, uniform
from ..thesis_batch_service_v1.controls import packet_features
from ..thesis_batch_service_v1.runtime import BatchEnvironment


def encode(obs,actions,config,arm):
    mode='history' if arm=='history' else 'VQ'
    rows=dict(packet_features(obs,config,mode))
    flows=('A0','A1','B0','B1','E1')
    ues=('ueA0','ueA1','ueB0','ueB1')
    # Shared expiry mask: no different packet population for different arms.
    packets=tuple(p for p in obs.packets if p.deadline>=obs.tick)
    lookup={p.packet_id:i for i,p in enumerate(packets)}
    x=[]
    for p in packets:
        identity=tuple(float(p.flow_id==f) for f in flows)+tuple(float(p.ue_id==u) for u in ues)
        x.append(tuple(np.clip([float(v) for v in rows[p.packet_id]],-4,4))+identity)
    if not x:
        x=[(0.,)*17]  # common empty-set sentinel, never an actionable packet
    selections=np.zeros((len(actions),len(x)),dtype=np.float64)
    for i,action in enumerate(actions):
        for pid in action:
            if pid is not None:
                selections[i,lookup[pid]]=1
    rates=[]
    for flow in flows:
        reports=[r for r in obs.reports if r.flow_id==flow]
        rates.append(sum(r.on_time for r in reports)/len(reports) if reports else 0.)
    global_features=tuple(float(v) for v in shared_forecast(obs,config))+(
        len(obs.packets)/102,len(obs.reports)/102,*rates)
    return (torch.tensor(x,dtype=torch.float64),torch.tensor(global_features,dtype=torch.float64),
            torch.from_numpy(selections))


class Policy(nn.Module):
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder=nn.Sequential(nn.Linear(17,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.actor=nn.Sequential(nn.Linear(48,32),nn.Tanh(),nn.Linear(32,1))
        self.value=nn.Sequential(nn.Linear(31,32),nn.Tanh(),nn.Linear(32,1))
        self.double()
        nn.init.normal_(self.actor[-1].weight,mean=0.,std=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,data):
        x,g,selections=data
        emb=self.encoder(x)
        context=torch.cat((emb.mean(dim=0),g))
        chosen=selections@emb
        count=selections.sum(dim=1,keepdim=True)/2
        inputs=torch.cat((chosen,context.expand(len(selections),-1),count),dim=1)
        return self.actor(inputs).flatten(),self.value(context).squeeze()


def parameter_sha(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def choose(logits,quantile,greedy):
    probs=torch.softmax(logits,dim=0).detach().cpu().numpy()
    if not np.isfinite(probs).all():
        raise ValueError('nonfinite categorical distribution')
    if greedy:
        return int(np.argmax(probs))
    return min(int(np.searchsorted(np.cumsum(probs),quantile,side='right')),len(probs)-1)


@dataclass
class Rollout:
    record: dict
    data: list
    choices: list
    logprobs: list
    rewards: list


def rollout(model,arm,config,packets,outcomes,*,greedy,stream,budget,collect=False):
    env=BatchEnvironment(config,packets,outcomes,guided=(arm=='VQ_guided'),simulator_factory=budget.factory)
    obs,actions=env.reset()
    data_list=[];choices=[];logprobs=[];rewards=[];action_signature=[]
    inference=[];index=0
    initial=env.initial_potential
    while not env.done:
        budget.check()
        start=time.perf_counter()
        encoded=encode(obs,actions,config,arm)
        with torch.no_grad():
            logits,value=model(encoded)
            selected=choose(logits,uniform('policy',*stream,index),greedy)
            logprob=torch.log_softmax(logits,dim=0)[selected].item()
        inference.append(time.perf_counter()-start)
        action=actions[selected]
        action_signature.append((obs.tick,tuple(sorted(pid for pid in action if pid is not None))))
        next_obs,reward,done,info=env.step(action)
        if collect:
            data_list.append(encoded);choices.append(selected);logprobs.append(logprob);rewards.append(float(reward))
        obs=next_obs;actions=info['actions'];index+=1
    budget.complete()
    ratio=F(sum(r.on_time for r in obs.reports),len(obs.packets))
    if ratio!=env.raw_terminal_reward:
        raise ValueError('public reward mismatch')
    if collect and abs(sum(rewards)-float(ratio-initial))>1e-10:
        raise ValueError('shaping changed complete episode reward')
    per_flow={}
    for flow in ('A0','A1','B0','B1','E1'):
        reports=[r for r in obs.reports if r.flow_id==flow]
        per_flow[flow]=None if not reports else sum(r.on_time for r in reports)/len(reports)
    record={'P_s':float(ratio),'reduced_fraction_numerator':ratio.numerator,'ratio_denominator':ratio.denominator,
            'generated':len(obs.packets),'on_time':sum(r.on_time for r in obs.reports),
            'flow':per_flow,'signature':action_signature,'arm':arm,'greedy':greedy,
            'inference_mean_seconds':float(np.mean(inference)),
            'inference_max_seconds':float(max(inference)),
            'report_payload_bytes':24*len(obs.reports),
            'final_tick':obs.tick,'attempts':len(obs.sent),
            'RB_symbols':len(obs.sent)*24,'raw_return':float(ratio),'initial_potential':float(initial)}
    return Rollout(record,data_list,choices,logprobs,rewards)


def ppo_objective(logits,old_logprobs,choices,advantages):
    """Pure scalar objective, also used by forward-only analytic preflight."""
    new=torch.stack([torch.log_softmax(x,dim=0)[a] for x,a in zip(logits,choices)])
    old=torch.as_tensor(old_logprobs,dtype=torch.float64)
    adv=torch.as_tensor(advantages,dtype=torch.float64)
    ratio=torch.exp(new-old)
    clipped=torch.clamp(ratio,1-spec()['ppo']['clip_ratio'],1+spec()['ppo']['clip_ratio'])
    loss=-torch.minimum(ratio*adv,clipped*adv).sum()/spec()['ppo']['actor_normalizer']
    entropy=sum(-(torch.softmax(x,dim=0)*torch.log_softmax(x,dim=0)).sum() for x in logits)
    return loss,entropy/spec()['ppo']['actor_normalizer']


class Learner:
    def __init__(self,seed):
        self.model=Policy(seed)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=spec()['ppo']['learning_rate'])
        self.update_count=0

    def update(self,trajectory,budget):
        cfg=spec()['ppo']
        target=return_targets(trajectory.rewards)
        with torch.no_grad():
            old_values=torch.stack([self.model(data)[1] for data in trajectory.data])
        advantages=(target-old_values).detach()
        info=[]
        for epoch in range(cfg['epochs_per_episode']):
            budget.check()
            pairs=[self.model(data) for data in trajectory.data]
            logits=[x[0] for x in pairs];values=torch.stack([x[1] for x in pairs])
            actor,entropy=ppo_objective(logits,trajectory.logprobs,trajectory.choices,advantages)
            value_loss=torch.mean((values-target)**2)
            loss=actor+cfg['value_coefficient']*value_loss-cfg['entropy_coefficient']*entropy
            if not torch.isfinite(loss):
                raise ValueError('nonfinite learning objective')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise ValueError('nonfinite parameter gradient')
            norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),cfg['gradient_norm'])
            self.optimizer.step()
            self.update_count+=1
            budget.note_update()
            info.append({'epoch':epoch,'actor':actor.item(),'critic':value_loss.item(),
                         'gradient_norm':float(norm),'loss':loss.item()})
        return info


def return_targets(rewards):
    returns=[];running=0.
    for reward in reversed(rewards):
        running+=reward;returns.append(running)
    return torch.tensor(list(reversed(returns)),dtype=torch.float64)
