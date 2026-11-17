"""Independent insertion and mapping, expressed without the execution constructor."""
import math
from copy import deepcopy
from fractions import Fraction as F
import numpy as np
import torch
from .common import RUN,read
from ..mainline_baseline_cache_trial_v1 import oracle as old


def plan_for(cell,plan=None):return read(RUN/'representation'/f'{cell}.json') if plan is None else plan


def joint_layout(cell,meta,baseline,plan=None):
    p=plan_for(cell,plan);out=old.layout(meta,baseline);target=p['joint_correction']['target']
    if target is not None:
        i=target['global_index'];k=out['active'].index(i)
        if k!=target['active_index']:raise ValueError('target active mapping mismatch')
        out['witness'].extend((i,k,target['q'],j) for j in target['bad'])
    return out


def joint_map(cell,meta,baseline,plan=None):
    p=plan_for(cell,plan);n,ids,relations=old.own_map(meta,baseline)
    w=len(old.layout(meta,baseline)['witness']);target=p['joint_correction']['target'];t=0 if target is None else len(target['bad'])
    move=lambda j:j if j<w else j+t
    kept=sorted([move(j) for j in ids]+list(range(w,w+t)));rels=deepcopy(relations)
    for r in rels:r['expected_row']=move(r['expected_row']);r['retained_high_row']=move(r['retained_high_row'])
    assert p['original_proxy_row_ids']==[move(j) for j in range(n)]
    return n+t,kept,rels


def joint_proxy(cell,l,b,meta,theta,delta,baseline,loss,u,plan=None):
    p=plan_for(cell,plan);oldvalue=old.full_proxy(l,b,meta,theta,delta,baseline,loss,u)
    target=p['joint_correction']['target']
    if target is None:return oldvalue
    lay=old.layout(meta,baseline);active=lay['active'];w=len(lay['witness'])
    radius=float(torch.tensor(delta,dtype=torch.float64).norm())
    t=torch.tensor(np.asarray(theta)+radius*np.asarray(u),dtype=torch.float64)
    named={};at=0
    for key,param in l.policy.named_parameters():named[key]=t[at:at+param.numel()].reshape(param.shape);at+=param.numel()
    with torch.no_grad():z=torch.func.functional_call(l.policy,named,(b['dx'][active],b['dp'][active],b['dm'][active])).numpy()
    k=active.index(target['global_index']);q=target['q'];margin=F(p['joint_correction']['positive_margin'])
    extra=[]
    for j in target['bad']:
        gap=F(float(z[k,q]))-F(float(z[k,j]))-margin
        extra.append(math.nextafter(float(gap),-math.inf))
    result=np.concatenate((oldvalue[:w],np.asarray(extra,dtype=np.float64),oldvalue[w:]))
    # Independent expression of the safe envelope, using exact G thresholds.
    for row,(i,kk,oldq,j) in enumerate(lay['witness']):
        m=meta[i];legal=[a for a,ok in enumerate(m['mask']) if ok];g={a:F(m['guidance'][a]) for a in legal}
        def pick(scores,domain):
            return min(domain,key=lambda a:(-float(scores[a]),m['deadlines'].get(m['actions'][a],10**30),m['actions'][a]))
        before=pick(baseline[i],legal);allowed=[a for a in legal if g[a]>=g[before]]
        newq=pick(z[kk],allowed);result[row]=float(z[kk,newq]-z[kk,j])
    return result
