"""Synthetic-only numerical specification of the proposed static guidance term.

No Torch, original network, optimizer or event-kernel imports. The tag guard
prevents this design entry from serving as an original-state execution API.
"""
from fractions import Fraction
import math
COUNTERS={'synthetic_objective_evaluations':0,'synthetic_logit_gradient_vectors':0}


def regrets(scores, mask, target, *, tag):
    if not tag.startswith('SYNTHETIC-'):
        raise ValueError('Only synthetic design examples are authorized here')
    if len(scores)!=len(mask) or not 0<=target<len(mask) or not mask[target]:
        raise ValueError('Invalid score/mask/target binding')
    g=[Fraction(v) for v in scores]; legal=[i for i,ok in enumerate(mask) if ok]
    if not legal or any(g[target]<g[i] for i in legal):
        raise ValueError('Frozen teacher target must be a legal scalar maximizer')
    scale=max(g[target]-g[i] for i in legal)
    return [((g[target]-g[i])/scale if scale else Fraction(0)) if mask[i] else Fraction(0)
            for i in range(len(g))]


def value_and_logit_gradient(logits, scores, mask, target, weight, *, tag):
    rho=regrets(scores,mask,target,tag=tag)
    if len(logits)!=len(mask) or not math.isfinite(weight) or weight<0:
        raise ValueError('Invalid numerical sample')
    legal=[i for i,ok in enumerate(mask) if ok]
    if any(not math.isfinite(logits[i]) for i in legal):
        raise ValueError('Nonfinite legal logits')
    COUNTERS['synthetic_objective_evaluations']+=1
    COUNTERS['synthetic_logit_gradient_vectors']+=1
    shift=max(logits[i] for i in legal)
    e={i:math.exp(logits[i]-shift) for i in legal}; denom=math.fsum(e.values())
    p=[e[i]/denom if mask[i] else 0. for i in range(len(mask))]
    expectation=math.fsum(p[i]*float(rho[i]) for i in legal)
    derivative=[weight*p[i]*(float(rho[i])-expectation) if mask[i] else 0. for i in range(len(mask))]
    return weight*expectation,derivative,p,[str(v) for v in rho]


def batch(samples):
    if not samples:raise ValueError('Empty batch')
    values=[value_and_logit_gradient(**sample) for sample in samples]
    n=len(values)
    return math.fsum(v[0] for v in values)/n,[[x/n for x in v[1]] for v in values]
