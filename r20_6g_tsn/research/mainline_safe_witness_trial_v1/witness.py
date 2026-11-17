"""Exact admissible action set and deterministic max-safe witness envelope."""
from fractions import Fraction as F
import numpy as np


def best(logits,m,actions):
    return min(actions,key=lambda j:(-float(logits[j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))


def domains(meta,old,active):
    result=[]
    for i in active:
        m=meta[int(i)];legal=[j for j,ok in enumerate(m['mask']) if ok]
        a=best(old[int(i)],m,legal);g=[F(v) for v in m['guidance']]
        result.append(tuple(j for j in legal if g[j]>=g[a]))
    return tuple(result)


def current(logits,safe,meta,active):
    return tuple(best(logits[k],meta[int(i)],safe[k]) for k,i in enumerate(active))


def vector(original,logits,witness,chosen,limit):
    out=np.asarray(original).copy()
    for row,(k,q,j) in enumerate(witness[:limit]):out[row]=float(logits[k,chosen[k]]-logits[k,j])
    return out


def jacobian(original,grads,witness,chosen,limit,radius):
    out=np.asarray(original).copy()
    for row,(k,q,j) in enumerate(witness[:limit]):
        if chosen[k]!=q:out[row]=radius*(grads[k,chosen[k]]-grads[k,j])
    return out
