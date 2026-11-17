"""Deterministic array fixtures; no business model, rollout, teacher, or saved checkpoint."""
from fractions import Fraction as F
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss


def fixture(variant,head,config,states):
    learner=Learner(variant,42,config)
    theta=flat(learner.policy).clone()
    if head=='nonzero':
        theta[2288:2304]=torch.linspace(-.12,.14,16,dtype=torch.float64)
        theta[2304]=.03
    elif head!='zero':raise ValueError('unregistered head fixture')
    index=torch.arange(states*9*27,dtype=torch.float64).reshape(states,9,27)
    x=torch.sin(index/37)/3+torch.cos(index/19)/8
    present=torch.ones((states,9),dtype=torch.bool)
    mask=torch.zeros((states,9),dtype=torch.bool)
    meta=[];targets=[]
    for k in range(states):
        legal=sorted(((3*a+k)%9 for a in range(3))) if k%4==0 else sorted(((2*a+k)%9 for a in range(1+k%9)))
        # Both modular steps above produce unique actions in their registered range.
        mask[k,legal]=True
        # Preserve at least one present-but-illegal position where possible.
        for j in range(9):
            if not mask[k,j] and j%3==0:present[k,j]=False
        all_tied=k%13==0
        scores=[F(0) for _ in range(9)]
        for pos,j in enumerate(legal):
            scores[j]=F(1) if all_tied else F(1)-F(pos//2,10)
        # Ensure non-tie two-candidate cases occur as well.
        if len(legal)==2 and not all_tied:scores[legal[1]]=F(9,10)
        target=max(legal,key=lambda j:scores[j]);targets.append(target)
        row=dict(actions=['a'+str(j) for j in range(9)],mask=mask[k].tolist(),
                 guidance=[str(v) for v in scores],critical=k%7!=0,
                 deadlines={'a'+str(j):(9-j)%3 for j in range(9)})
        meta.append(row)
    batch=min(states,16);idx=torch.arange(batch);ids=(idx*3+1)%states
    b=dict(dx=x,dp=present,dm=mask,dt=torch.tensor(targets),
           dw=torch.linspace(.5,1.5,states,dtype=torch.float64),
           x=x,p=present,mask=mask,t=torch.tensor(targets),w=torch.ones(states,dtype=torch.float64),
           idx=idx,ids=ids,second=(idx*5+2)%states,lam=.52)
    with torch.no_grad():
        old=forward(learner.policy,theta,x,present,mask)
        b['action']=torch.tensor([int(torch.nonzero(m)[0]) for m in mask])
        b['oldlogp']=torch.distributions.Categorical(logits=old).log_prob(b['action'])
        b['adv']=torch.linspace(-1,1,states,dtype=torch.float64)
        old_loss=float(policy_loss(learner,b,theta))
    delta=torch.zeros_like(theta)
    delta[2288:2304]=torch.linspace(.002,.005,16,dtype=torch.float64)
    delta[0]=.0007
    return learner,b,meta,theta,delta,old.numpy(),old_loss


def counts():
    return dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0,
                parameter_evaluations=0,jacobian_evaluations=0,analytic_jacobian_legal_actions=0,autograd_calls=0)


def points(constructor):
    a=constructor.start.copy();b=a*.5;b[1]=.01
    return [a,b]
