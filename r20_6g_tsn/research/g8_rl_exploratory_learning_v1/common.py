from fractions import Fraction as F
from hashlib import sha256
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha,store,load,KEYS
from ..g8_three_arm_mvp_v1.core import parameter_hash
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_exploratory_learning_v1'
PROTO=BASE/'docs/G8_RL_EXPLORATORY_LEARNING_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_EXPLORATORY_LEARNING_FINDINGS_20261015.md'
ARMS=('noVQ','VQ');SEEDS=(42,43,44)
COST_KEYS=('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
SIGNS=(1,1,1,-1,-1)


def scenario(template,split,index):
    t=deepcopy(template);t['id']=f'development/RL-S2-exploration/{split}/{index}'
    threshold=(1<<64)//10
    t['private_TB_outcomes']={q['packet_id']:[int.from_bytes(sha256(
        f'G8-RL-S2-exploration-v1|{split}|{index}|{q["packet_id"]}|{a}'.encode()).digest()[:8],'big')>=threshold for a in (0,1)]
        for q in t['packets']}
    return t


def costs(values,baseline):
    return np.asarray([float(100*s*(F(values[k])-F(baseline[k]))) for k,s in zip(COST_KEYS,SIGNS)],dtype=np.float64)


def features(obs,ctx,view,history,baseline,slot,arm):
    fs=sorted(obs.flows,key=lambda v:v.contract.flow_id);horizon=64*30720
    state=[ctx.tick/horizon,obs.cqf_phase_ticks/30720,slot/12,len(obs.packets)/16,len(ctx.candidates)/8]
    for v in fs:state += [v.N/32,v.M/8,v.U/horizon,float(F(v.M,v.N)-v.contract.epsilon) if v.N else -float(v.contract.epsilon),(ctx.tick-v.watermark)/30720]
    for v in fs:
        state += [float(v.Z/(1+v.Z)) if arm=='VQ' else 0,
                  float(v.Y/(v.contract.period+v.Y)) if arm=='VQ' and v.Y is not None else 0]
    assert len(state)==33
    flows={v.contract.flow_id:v for v in fs};candidates={q.packet_id:q for q in ctx.candidates};rows=[]
    for j,a in enumerate(view.actions):
        q=candidates.get(a);v=flows[q.flow_id] if q is not None else None
        extra=[int(q is None),int(a==baseline),int(v is not None and v.contract.has_time),
            (ctx.tick-q.generation_tick)/30720 if q else 0,(q.deadline_tick-ctx.tick)/30720 if q else 0,
            (q.ready_tick-ctx.tick)/30720 if q else 0,q.attempt_count/2 if q else 0,
            q.pdu_bits/ctx.budget_bits if q else 0,view.H[j][0]/2,view.H[j][1]/2,
            v.N/32 if v else 0,v.M/8 if v else 0,v.U/horizon if v else 0,
            float(v.contract.epsilon) if v else 0,float(v.contract.eta) if v and v.contract.eta is not None else 0,
            float(v.Z/(1+v.Z)) if v and arm=='VQ' else 0,
            float(v.Y/(v.contract.period+v.Y)) if v and arm=='VQ' and v.Y is not None else 0]
        rows.append(state+extra)
    x=np.clip(np.asarray(rows,dtype=float),-10,10);s=np.clip(np.asarray(state,dtype=float),-10,10)
    assert x.shape[1]==50 and np.isfinite(x).all() and np.isfinite(s).all()
    return x,s


class Networks:
    def __init__(self,seed):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actor=torch.nn.Sequential(torch.nn.Linear(50,32),torch.nn.Tanh(),torch.nn.Linear(32,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double()
            self.critic=torch.nn.Sequential(torch.nn.Linear(33,32),torch.nn.Tanh(),torch.nn.Linear(32,5)).double()
        with torch.no_grad():
            self.actor[-1].weight.zero_();self.actor[-1].bias.zero_()
            self.critic[-1].weight.zero_();self.critic[-1].bias.zero_()
        assert sum(p.numel() for m in (self.actor,self.critic) for p in m.parameters())<10000
        self.generator=torch.Generator().manual_seed(seed+20261015)

    def probabilities(self,x,mask):
        logits=self.actor(x).squeeze(-1)+.1*x[:,34]
        return torch.softmax(logits.masked_fill(~mask,-torch.inf),dim=-1)


class Budget:
    def __init__(self):self.started=time.monotonic();self.count=0
    @classmethod
    def resume(cls):
        obj=object.__new__(cls);obj.started=read(OUT/'clock.json')['started_monotonic']
        obj.count=len(list((OUT/'counter').glob('*.json')));return obj
    def begin(self,label):
        if self.count>=580:raise RuntimeError('execution budget exhausted')
        if time.monotonic()-self.started>=1800:raise TimeoutError('30-minute experiment limit')
        self.count+=1
        write(OUT/'counter'/f'{self.count:03d}.json',dict(label=label,count=self.count,elapsed_seconds=time.monotonic()-self.started))
    def elapsed(self):return time.monotonic()-self.started
