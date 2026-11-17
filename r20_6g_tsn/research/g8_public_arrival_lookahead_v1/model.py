"""Pure causal arrival extrapolation and a finite fixed-EDF forecast."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from types import SimpleNamespace as NS
from ..g8_continuation_attribution_v1.public_dp import PublicDP
from ..stage8c4g.exact import calendar_after


def history_packets(packets,now):
    result=[]
    for p in packets:
        assert p.generation<=now
        result.append(dict(packet_id=p.packet_id,flow_id=p.flow_id,generation=p.generation,
            deadline=p.deadline,ready=p.ready,payload=p.payload))
    return sorted(result,key=lambda p:(p['generation'],p['packet_id']))


def predict(history,flows,now,last_start):
    groups=defaultdict(list);contracts={v.contract.flow_id:v.contract for v in flows}
    assert all(p['generation']<=now for p in history)
    for p in history:
        c=contracts[p['flow_id']];groups[p['flow_id'],p['generation']%c.period].append(p['generation'])
    forecasts=[];sources=[]
    for (fid,residue),stamps in sorted(groups.items()):
        stamps=sorted(stamps)
        if len(stamps)<2:continue
        gaps=[b-a for a,b in zip(stamps,stamps[1:])];gap=gaps[0];c=contracts[fid]
        if gap<=0 or gap%c.period or any(g!=gap for g in gaps):continue
        gen=stamps[-1]+gap;sources.append(dict(flow=fid,residue=residue,observations=stamps,interval=gap))
        while gen<=last_start:
            assert gen>now
            forecasts.append(dict(packet_id=f'forecast/{fid}/{gen}',flow_id=fid,generation=gen,
                deadline=gen+c.deadline,payload=c.payload))
            gen+=gap
    return sorted(forecasts,key=lambda p:(p['generation'],p['packet_id'])),sources


class Lookahead(PublicDP):
    def __init__(self,model,obs,ctx,history,depth,arrivals):
        super().__init__(model,obs,ctx)
        assert depth in (4,8)
        self.depth=depth;self.end=self.view.end+(depth-4)//2*model.calendar_period_ticks
        prospective=tuple(calendar_after(model,ctx.tick,self.end+2*model.calendar_period_ticks))
        forecast,sources=predict(history,obs.flows,ctx.tick,prospective[depth-1].start_tick) if arrivals else ([],[])
        self.forecasts,self.forecast_sources=forecast,sources
        extra=tuple(NS(**p,ready=p['generation']+model.preparation_ticks,attempts=0,
            acknowledged=False,predicted_delivery=None) for p in forecast)
        self.pp=(*self.pp,*extra);assert len(self.pp)<=32,'complete forecast packet budget'
        self.ops=prospective
        self.delivery=tuple(model.optimistic_delivery(o.end_tick) for o in self.ops)
        self.ready=tuple(o.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks for o in self.ops)
        assert all(self.ready[k]<=self.ops[k+1].start_tick for k in range(depth-1))
        self.owner=tuple(self.fids.index(p.flow_id) for p in self.pp)
        self.counted=tuple(p.deadline<=self.end for p in self.pp)
        self.q=tuple(sum(self.owner[j]==i and self.counted[j] for j in range(len(self.pp))) for i in range(len(self.fids)))
        self.eligible=tuple(tuple(k for k,o in enumerate(self.ops) if self.delivery[k]<=p.deadline
            and model.pdu_bits(p.payload)<=o.budget_bits) for p in self.pp)
        self.initial=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery if p.predicted_delivery is not None else -1) for p in self.pp)
        self.ids=tuple(p.packet_id for p in self.pp)
        self.calls=0

    def outcome(self,state):
        x=tuple(sum(s[2] for j,s in enumerate(state) if self.owner[j]==i and self.counted[j]) for i in range(len(self.fids)))
        u=[]
        for i,v in enumerate(self.obs.flows):
            total=0
            if self.view.time_masks[i]:
                events=[]
                for j,p in enumerate(self.pp):
                    if self.owner[j]!=i:continue
                    _,_,ok,d=state[j]
                    if ok and self.ctx.tick<=d<=self.end:events.append((d,0))
                    if not ok and self.ctx.tick<=p.deadline<=self.end:events.append((p.deadline,1))
                cursor=self.ctx.tick;first=v.first_missed_deadline
                for t,kind in sorted(events)+[(self.end,2)]:
                    if first is not None:total+=max(0,t-max(cursor,first+v.contract.survival_ticks+1))
                    cursor=t
                    if kind==0:first=None
                    elif kind==1 and first is None:first=t
            u.append(total)
        return x,tuple(u)

    def calculate(self,keep_laws=False):
        @lru_cache(None)
        def follow(k,state):
            self.calls+=1;assert self.calls<=20000,'complete forecast node budget'
            if k==self.depth:
                if keep_laws:
                    x,u=self.outcome(state);return ((F(1),x,u),)
                return self.metrics(state)
            aa=[a for a in self.allowed(k,state) if a is not None]
            a=min(aa,key=lambda j:(self.pp[j].deadline,self.pp[j].packet_id)) if aa else None
            return force(k,state,a)

        def force(k,state,a):
            branches=self.children(k,state,a)
            if keep_laws:
                merged=defaultdict(F)
                for p,nxt in branches:
                    for w,x,u in follow(k+1,nxt):merged[x,u]+=p*w
                return tuple((w,x,u) for (x,u),w in sorted(merged.items()))
            values=[F(0)]*5
            for p,nxt in branches:
                for j,v in enumerate(follow(k+1,nxt)):values[j]+=p*v
            return tuple(values)

        actions=tuple(self.ids.index(a) if a!='idle' else None for a in self.view.actions)
        result=tuple(force(0,self.initial,a) for a in actions)
        if keep_laws:assert all(sum(w for w,_,_ in rr)==1 for rr in result)
        follow.cache_clear()
        return result


def choose_action(problem,vectors,ctx):
    cp={p.packet_id:p for p in ctx.candidates}
    k=min((j for j,ok in enumerate(problem.view.h_mask) if ok),key=lambda j:(vectors[j][0]+vectors[j][1],
        cp[problem.view.actions[j]].deadline_tick if problem.view.actions[j]!='idle' else 10**30,problem.view.actions[j]))
    return problem.view.actions[k]
