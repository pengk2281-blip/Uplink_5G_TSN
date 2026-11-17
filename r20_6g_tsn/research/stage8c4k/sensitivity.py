"""Only public DTOs; immutable debt, no contract/session truth inference."""
from fractions import Fraction as F

def empirical(N,M,epsilon):
    if not 0<=M<=N:raise ValueError('invalid released counts')
    p=F(M,N) if N else None
    good,bad=F(M,N+1),F(M+1,N+1)
    return dict(N=N,M=M,p=p,margin=epsilon-p if p is not None else None,
        added_success_change=good-p if p is not None else None,
        added_miss_change=bad-p if p is not None else None,
        branch_sensitivity=bad-good,replacement_sensitivity=F(1,N) if N else None,
        excess_sensitivity=max(F(0),bad-epsilon)-max(F(0),good-epsilon),
        boundary_crossing=good<=epsilon<bad,contract_exposure=None)

def exposures(obs):
    return {v.contract.flow_id: max(1,v.N+sum(p.flow_id==v.contract.flow_id and
        p.deadline>v.watermark for p in obs.packets)) for v in obs.flows}

def scores(obs,O):
    d=exposures(obs)
    return tuple(sum(v.Z*x/d[v.contract.flow_id]-(v.Y*u/v.contract.period**2 if v.Y is not None else 0)
        for v,x,u in zip(obs.flows,dx,du)) for dx,du in zip(O.delta_X,O.delta_U))

def best(values,O,ctx):
    pp={p.packet_id:p for p in ctx.candidates}
    return min((a for a,ok in zip(O.action_ids,O.legal_mask) if ok),
        key=lambda a:(-values[O.action_ids.index(a)],pp[a].deadline_tick if a in pp else 10**30,a))

def sensitivity_action(obs,O,ctx):return best(scores(obs,O),O,ctx)

def feature_rows(obs,O,ctx,G):
    d=exposures(obs);ss=scores(obs,O);pp={p.packet_id:p for p in obs.packets};vv={v.contract.flow_id:v for v in obs.flows}
    rows=[]
    for j,(a,ok) in enumerate(zip(O.action_ids,O.legal_mask)):
        if not ok:continue
        p=pp.get(a);v=vv.get(p.flow_id) if p else None
        e=empirical(v.N,v.M,v.contract.epsilon) if v else {}
        rows.append(dict(action=a,flow=p.flow_id if p else None,traffic_class=v.contract.traffic_class if v else None,
            Z=v.Z if v else F(0),Y=v.Y/v.contract.period if v and v.Y is not None else None,
            **e,d=d[p.flow_id] if p else None,S1=e.get('branch_sensitivity',F(0)),
            retry=p.attempts if p else 0,H=O.H[j],slack=p.deadline-ctx.tick if p else None,
            O_X=O.X[j],O_U=O.U[j],G=G[j],G6=ss[j]))
    return rows
