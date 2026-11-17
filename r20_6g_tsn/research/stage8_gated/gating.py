"""Exact rational Pareto audit, not a global dominance theorem.

The candidate set is not deployed unless all safety/admission gates pass.
No scalar argmax or near-tie cutoff deletes a candidate here.
"""
from dataclasses import dataclass, replace
from fractions import Fraction as F
from ..stage8c4n.structure import safety, features
from ..stage8c4h.runtime import guidance

@dataclass(frozen=True)
class Gate:
    actions: tuple
    hard: tuple
    mask: tuple
    vectors: tuple
    witnesses: tuple
    interval_certificate: int | None

def dominates(a,b):
    return all(x>=y for x,y in zip(a,b)) and any(x>y for x,y in zip(a,b))

def candidate_set(model,obs,O,ctx):
    view=safety(model,obs,ctx)
    assert view.actions==O.action_ids and view.H==O.H and view.h_mask==O.legal_mask
    assert all(v.Z>=0 and (v.Y is None or v.Y>=0) for v in obs.flows)
    vectors=[]
    for j in range(len(O.action_ids)):
        row=[]
        for i,v in enumerate(obs.flows):
            # Separate axes; no comparison between different units or flows.
            row.extend((O.X[j][i],v.Z*O.delta_X[j][i]))
            if v.contract.has_time and O.time_masks[i]:
                row.extend((-O.U[j][i]/v.contract.period,-v.Y*O.delta_U[j][i]/v.contract.period**2))
        vectors.append(tuple(row))
    witnesses=[]; mask=list(view.mask)
    allowed=[i for i,ok in enumerate(view.mask) if ok]
    for j in allowed:
        ws=tuple(i for i in allowed if dominates(vectors[i],vectors[j]))
        if ws: mask[j]=False
        witnesses.append((j,ws))
    assert any(mask)
    return Gate(O.action_ids,view.h_mask,tuple(mask),tuple(vectors),tuple(witnesses),view.dominance),view

def simple_choices(obs,O,ctx,gate):
    allowed=[j for j,ok in enumerate(gate.mask) if ok]
    pp={p.packet_id:p for p in obs.packets}; vv={v.contract.flow_id:v for v in obs.flows}
    def tie(j):
        p=pp.get(gate.actions[j]); return (p.deadline if p else 10**30,gate.actions[j])
    def val(j,kind):
        p=pp.get(gate.actions[j]);v=vv[p.flow_id] if p else None
        if v is None:return F(0)
        if kind=='F1':return F(v.M,v.N)-v.contract.epsilon if v.N else -v.contract.epsilon
        if kind=='F2':return v.Z+(v.Y/v.contract.period if v.Y is not None else F(0))
        if kind=='F3':return v.ewma-v.contract.epsilon
        raise ValueError(kind)
    return {k:gate.actions[min(allowed,key=lambda j:(-val(j,k),*tie(j)))] for k in ('F1','F2','F3')}

def public_features(obs,O,ctx):
    from ..stage8c4k.sensitivity import feature_rows
    rows=feature_rows(obs,O,ctx,guidance(obs,O));vv={v.contract.flow_id:v for v in obs.flows}
    for row in rows:
        v=vv.get(row['flow']);row['EWMA']=v.ewma-v.contract.epsilon if v else F(0)
    return rows

def frozen_choices(model,obs,O,ctx,gate,view):
    # These are remasked historical checkpoints, not newly trained Gated RL/BC.
    from rl_training.stage8c4n_learning import Learner,pack,torch,phash
    from .common import ROOT
    if not hasattr(frozen_choices,'models'): frozen_choices.models={}
    torch.set_num_threads(1); result={}
    for variant,kind in (('B5','F4_archived_BC'),('B4','F5_archived_RL')):
        for seed in (42,7,19):
            key=(variant,seed)
            if key not in frozen_choices.models:
                frozen_choices.models[key]=Learner.load(ROOT/f'artifacts/stage8c4n/{variant}/seed{seed}/checkpoint6.pt')
            l=frozen_choices.models[key];before=phash(l.policy)
            f,_=features(model,obs,ctx,view,variant);x,p,m=pack([dict(features=f,mask=gate.mask)])
            with torch.no_grad():
                logits=l.policy(x,p,m)[0,:len(gate.mask)]
                pp={p.packet_id:p for p in obs.packets}
                ix=min((j for j,v in enumerate(logits) if v==logits.max()),key=lambda j:
                    (pp[gate.actions[j]].deadline if gate.actions[j] in pp else 10**30,gate.actions[j]))
            assert before==phash(l.policy) and gate.mask[ix]
            result[f'{kind}_{seed}']=gate.actions[ix]
    return result

def core_audit():
    from ..stage8c3c.test_structured import fixture,MODEL
    from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
    origin=3072000
    histories=((1,0,0,0,0,0,1,1),(1,0,0,0,0,0,0,1,0,1),(1,0,0,0,0,0,0,1,0,1))
    zs=[]
    for h in histories:
        z=F(0)
        for miss in h:z=max(F(0),z+miss-F(1,10))
        zs.append(z)
    ob,ctx,_=fixture(deadlines=(origin+61440,origin+56400,origin+56400),z=tuple(zs),classes=('B_legacy',)*3,origin=origin)
    ob=replace(ob,flows=tuple(replace(v,N=len(h),M=sum(h)) for v,h in zip(ob.flows,histories)))
    O=OptimizedJointOpportunity(MODEL).calculate(ob,ctx);gate,view=candidate_set(MODEL,ob,O,ctx)
    scores=guidance(ob,O);top=max(g for g,ok in zip(scores,gate.hard) if ok)
    rows=[dict(action=a,hard=gate.hard[j],retained=gate.mask[j],vector=gate.vectors[j],
        teacher_regret=top-scores[j],known_core_error=gate.mask[j] and scores[j]<top) for j,a in enumerate(gate.actions)]
    return dict(rows=rows,C1_all_retained_actions_safe=not any(r['known_core_error'] for r in rows),
        scope='original C1 contract/history and frozen finite exact-O teacher; no global optimality claim',
        guard_repaired_after_result=False,policy_updates=0)
