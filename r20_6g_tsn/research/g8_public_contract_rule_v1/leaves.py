"""Public four-opportunity terminal distribution; no simulator capability."""
from dataclasses import dataclass, replace
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from ..stage8c4g.exact import calendar_after
from ..stage8c4n.structure import safety
from ...structured_rl.contracts import load_settings


@dataclass(frozen=True)
class Distribution:
    actions: tuple
    legal: tuple
    H: tuple
    time_masks: tuple
    flow_ids: tuple
    end: int
    q: tuple
    leaves: tuple
    nodes: int


def calculate(model,obs,ctx):
    view=safety(model,obs,ctx,use_dominance=False);limits=load_settings()['opportunity']
    pp=tuple(p for p in obs.packets if not p.feedback_pending and p.route=='radio')
    assert len(pp)<=limits['max_known_active_packets']
    maxD=max(ctx.tick,max((p.deadline for p in pp),default=ctx.tick))
    ops=tuple(calendar_after(model,ctx.tick,max(maxD,ctx.tick+2*model.calendar_period_ticks)))
    depth=min(limits['depth'],len(ops));assert depth==4
    delivery=tuple(model.optimistic_delivery(o.end_tick) for o in ops)
    ready=tuple(o.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks for o in ops)
    end=max(max(delivery[:depth]),min(maxD,ops[depth-1].start_tick+model.calendar_period_ticks))
    assert all(p.deadline<=end for p in pp), 'known cohort outside frozen terminal'
    flows=tuple(v.contract.flow_id for v in obs.flows);nf=len(flows)
    own=tuple(flows.index(p.flow_id) for p in pp)
    q=tuple(sum(i==f for i in own) for f in range(nf))
    eligible=tuple(tuple(k for k,o in enumerate(ops) if model.pdu_bits(p.payload)<=o.budget_bits
                        and delivery[k]<=p.deadline) for p in pp)
    initial=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery if p.predicted_delivery is not None else -1) for p in pp)
    index={p.packet_id:j for j,p in enumerate(pp)}
    roots=tuple(index[p.packet_id] for p in ctx.candidates)
    pbad=model.tb_failure_probability;nodes=0

    def H(k,j,state):
        a,r,ok,_=state[j]
        if ok or a>=model.max_attempts:return (0,0)
        def best(start):
            return max((2 if a+1<model.max_attempts and any(l>t and ops[l].start_tick>=ready[t]
                for l in eligible[j]) else 1 for t in eligible[j] if t>=start and ops[t].start_tick>=r),default=0)
        return best(k),best(k+1)

    def choices(k,state):
        cc=[j for j,(a,r,ok,_) in enumerate(state) if not ok and a<model.max_attempts
            and r<=ops[k].start_tick and k in eligible[j]]
        if not cc:return (None,)
        levels=[]
        for j in cc:
            now,skip=H(k,j,state)
            levels.append(0 if now>0 and skip==0 else 1 if now==2 and skip<2 else 2)
        level=min(levels)
        return tuple(j for j,l in zip(cc,levels) if l==level) if level<2 else (*cc,None)

    def terminal(state):
        x=[0]*nf;u=[0]*nf
        for j,(_,_,ok,_) in enumerate(state):x[own[j]]+=ok
        for i,v in enumerate(obs.flows):
            if not view.time_masks[i]:continue
            events=[]
            for j,p in enumerate(pp):
                if own[j]!=i:continue
                _,_,ok,d=state[j]
                if ok and ctx.tick<=d<=end:events.append((d,0))
                if ctx.tick<=p.deadline<=end and not ok:events.append((p.deadline,1))
            first=v.first_missed_deadline;cursor=ctx.tick
            for t,kind in sorted(events):
                if first is not None:u[i]+=max(0,t-max(cursor,first+v.contract.survival_ticks+1))
                cursor=t
                if kind==0:first=None
                elif first is None:first=t
            if first is not None:u[i]+=max(0,end-max(cursor,first+v.contract.survival_ticks+1))
        return tuple(x),tuple(u)

    @lru_cache(None)
    def follow(k,state):
        nonlocal nodes
        nodes+=1;assert nodes<=limits['max_nodes'],'complete distribution node budget'
        if k==depth:
            x,u=terminal(state);return ((F(1),x,u),)
        allowed=[j for j in choices(k,state) if j is not None]
        a=min(allowed,key=lambda j:(pp[j].deadline,pp[j].packet_id)) if allowed else None
        return force(k,state,a)

    def force(k,state,a):
        if a is None:return follow(k+1,state)
        merged=defaultdict(F)
        for ok,prob in ((True,1-pbad),(False,pbad)):
            if prob==0:continue
            st=list(state);st[a]=(state[a][0]+1,ready[k],ok,delivery[k] if ok else -1)
            for weight,x,u in follow(k+1,tuple(st)):merged[x,u]+=prob*weight
        return tuple((weight,x,u) for (x,u),weight in sorted(merged.items()))

    rows=tuple(force(0,initial,a) for a in (*roots,None))
    assert all(sum(w for w,_,_ in row)==1 for row in rows)
    hh=tuple(H(0,j,initial) for j in roots)+((0,0),)
    assert hh==view.H
    return Distribution(view.actions,view.h_mask,hh,view.time_masks,flows,end,q,rows,nodes)


def costs(obs,d):
    nf=len(obs.flows);nt=sum(v.contract.has_time for v in obs.flows)
    values=[];means=[]
    for row in d.leaves:
        total=F(0);EX=[F(0)]*nf;EU=[F(0)]*nf
        for weight,x,u in row:
            avg=F(0);time=F(0)
            for i,v in enumerate(obs.flows):
                D=v.N+d.q[i]
                if D:avg+=max(F(0),F(v.M+d.q[i]-x[i],D)-v.contract.epsilon)/nf
                EX[i]+=weight*x[i];EU[i]+=weight*u[i]
                if v.contract.has_time:
                    gap=obs.tick-v.watermark
                    if d.time_masks[i]:
                        prior=v.U+(max(0,obs.tick-max(v.watermark,v.first_missed_deadline+v.contract.survival_ticks+1))
                                   if v.first_missed_deadline is not None else 0)
                        amount=prior+u[i]
                    else:
                        # Same conservative constant for every action; no hidden gap lookup.
                        amount=v.U+gap
                    time+=max(F(0),F(amount,d.end)-v.contract.eta)/nt
            total+=weight*(avg+time)
        values.append(total);means.append((tuple(EX),tuple(EU)))
    return tuple(values),tuple(means)


def select(obs,ctx,d,values):
    pp={p.packet_id:p for p in ctx.candidates}
    j=min((j for j,ok in enumerate(d.legal) if ok),key=lambda j:(values[j],
        pp[d.actions[j]].deadline_tick if d.actions[j]!='idle' else 10**30,d.actions[j]))
    return d.actions[j]
