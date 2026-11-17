"""Exact finite public-cohort control model, not a full-session oracle."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from ..stage8c4g.exact import calendar_after
from ..stage8c4n.structure import safety


class Limit(Exception):pass


class PublicDP:
    def __init__(self,model,obs,ctx):
        assert model.tb_failure_probability==F(1,10)
        self.model,self.obs,self.ctx=model,obs,ctx
        self.view=safety(model,obs,ctx,use_dominance=False)
        self.pp=tuple(p for p in obs.packets if not p.feedback_pending and p.route=='radio')
        self.ops=tuple(calendar_after(model,ctx.tick,max(ctx.tick+2*model.calendar_period_ticks,
            max((p.deadline for p in self.pp),default=ctx.tick))))
        self.depth=4;assert len(self.ops)>=self.depth
        self.delivery=tuple(model.optimistic_delivery(o.end_tick) for o in self.ops)
        self.ready=tuple(o.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks for o in self.ops)
        assert all(self.ready[k]<=self.ops[k+1].start_tick for k in range(self.depth-1))
        self.end=self.view.end;assert all(p.deadline<=self.end for p in self.pp)
        self.fids=tuple(v.contract.flow_id for v in obs.flows)
        self.owner=tuple(self.fids.index(p.flow_id) for p in self.pp)
        self.q=tuple(self.owner.count(i) for i in range(len(self.fids)))
        self.eligible=tuple(tuple(k for k,o in enumerate(self.ops) if self.delivery[k]<=p.deadline
            and model.pdu_bits(p.payload)<=o.budget_bits) for p in self.pp)
        self.initial=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery if p.predicted_delivery is not None else -1) for p in self.pp)
        self.ids=tuple(p.packet_id for p in self.pp)
        self.root_actions=tuple(self.ids.index(a) if a!='idle' else None for a,ok in zip(self.view.actions,self.view.h_mask) if ok)
        self.nodes=0;self.combinations=0;self.brute_nodes=0

    def allowed(self,k,state):
        actions=[];levels=[]
        for j,(attempt,ready,ok,_) in enumerate(state):
            if ok or attempt>=self.model.max_attempts or ready>self.ops[k].start_tick or k not in self.eligible[j]:continue
            def remaining(start):
                return max((2 if attempt+1<self.model.max_attempts and any(z>t and self.ops[z].start_tick>=self.ready[t]
                    for z in self.eligible[j]) else 1 for t in self.eligible[j] if t>=start and self.ops[t].start_tick>=ready),default=0)
            now,skip=remaining(k),remaining(k+1)
            actions.append(j);levels.append(0 if now and not skip else 1 if now==2 and skip<2 else 2)
        level=min(levels,default=2)
        return tuple(a for a,l in zip(actions,levels) if l==level) if level<2 else (*actions,None)

    def children(self,k,state,a):
        if a is None:return ((F(1),state),)
        result=[]
        for ok,prob in ((False,F(1,10)),(True,F(9,10))):
            nxt=list(state);nxt[a]=(state[a][0]+1,self.ready[k],ok,self.delivery[k] if ok else -1)
            result.append((prob,tuple(nxt)))
        return tuple(result)

    def outcome(self,state):
        x=tuple(sum(s[2] for j,s in enumerate(state) if self.owner[j]==i) for i in range(len(self.fids)))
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
                for tick,kind in sorted(events)+[(self.end,2)]:
                    if first is not None:total+=max(0,tick-max(cursor,first+v.contract.survival_ticks+1))
                    cursor=tick
                    if kind==0:first=None
                    elif kind==1 and first is None:first=tick
            u.append(total)
        return x,tuple(u)

    def metrics(self,state):
        x,u=self.outcome(state);rates=[];avg=time=F(0);satisfied=0;missed=0
        nt=sum(v.contract.has_time for v in self.obs.flows)
        for i,v in enumerate(self.obs.flows):
            n=v.N+self.q[i];m=v.M+self.q[i]-x[i];assert 0<=m<=n
            rate=F(m,n) if n else F(0);rates.append(rate);missed+=m
            avg+=max(F(0),rate-v.contract.epsilon)/len(self.fids)
            ok=rate<=v.contract.epsilon
            if v.contract.has_time:
                if self.view.time_masks[i]:
                    prior=v.U+(max(0,self.ctx.tick-max(v.watermark,v.first_missed_deadline+v.contract.survival_ticks+1))
                        if v.first_missed_deadline is not None else 0)
                    amount=prior+u[i]
                else:amount=v.U+self.ctx.tick-v.watermark
                time+=max(F(0),F(amount,self.end)-v.contract.eta)/nt
                ok=ok and F(amount,self.end)<=v.contract.eta
            satisfied+=ok
        return avg,time,max(rates),F(missed),1-F(satisfied,len(self.fids))

    @lru_cache(None)
    def edf(self,k,state):
        if k==self.depth:
            x,u=self.outcome(state);return ((F(1),x,u),)
        allowed=self.allowed(k,state)
        aa=[a for a in allowed if a is not None]
        a=min(aa,key=lambda j:(self.pp[j].deadline,self.pp[j].packet_id)) if aa else None
        return self.edf_force(k,state,a)

    def edf_force(self,k,state,a):
        merged=defaultdict(F)
        for p,nxt in self.children(k,state,a):
            for w,x,u in self.edf(k+1,nxt):merged[x,u]+=p*w
        return tuple((w,x,u) for (x,u),w in sorted(merged.items()))

    @lru_cache(None)
    def best_J(self,k,state):
        if k==self.depth:
            m=self.metrics(state);return m[0]+m[1]
        actions=self.root_actions if k==0 else self.allowed(k,state)
        return min(sum((p*self.best_J(k+1,nxt) for p,nxt in self.children(k,state,a)),F(0)) for a in actions)

    @staticmethod
    def prune(values):
        result=[]
        for v in sorted(set(values)):
            if any(all(x<=y for x,y in zip(w,v)) for w in result):continue
            result=[w for w in result if not all(x<=y for x,y in zip(v,w))];result.append(v)
        if len(result)>10000:raise Limit('Pareto points > 10000')
        return tuple(result)

    @lru_cache(None)
    def frontier(self,k,state):
        self.nodes+=1
        if self.nodes>100000:raise Limit('states > 100000')
        if k==self.depth:return (self.metrics(state),)
        actions=self.root_actions if k==0 else self.allowed(k,state);vectors=[]
        for a in actions:
            children=self.children(k,state,a);sets=[self.frontier(k+1,nxt) for _,nxt in children]
            for combination in product(*sets):
                self.combinations+=1
                if self.combinations>2000000:raise Limit('candidate vectors > 2000000')
                vectors.append(tuple(sum((prob*vec[i] for (prob,_),vec in zip(children,combination)),F(0)) for i in range(5)))
        return self.prune(vectors)

    def brute_J(self,k,state):
        # Independent recursion without memoization or Pareto pruning.
        self.brute_nodes+=1
        if self.brute_nodes>100000:raise Limit('independent exhaustive nodes > 100000')
        if k==self.depth:
            m=self.metrics(state);return m[0]+m[1]
        actions=self.root_actions if k==0 else self.allowed(k,state)
        results=[]
        for a in actions:
            subtotal=F(0)
            for p,nxt in self.children(k,state,a):subtotal+=p*self.brute_J(k+1,nxt)
            results.append(subtotal)
        return min(results)
