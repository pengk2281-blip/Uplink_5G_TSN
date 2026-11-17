"""Independent known-cohort reference; no simulator, private outcomes or actor.

Root Q under exact continuation and fixed H-EDF moments are different objects.
Pending coordinates remain explicit unknowns. All probability arithmetic exact.
"""
from fractions import Fraction as F
from functools import lru_cache


class Window:
    def __init__(self,model,obs,ctx,view,depth=4,ops_override=None):
        self.m,self.obs,self.ctx,self.view=model,obs,ctx,view
        self.pp=tuple(p for p in obs.packets if not p.feedback_pending and p.route=='radio')
        self.flows=tuple(v.contract.flow_id for v in obs.flows)
        self.lookup={p.packet_id:j for j,p in enumerate(self.pp)}
        maxD=max(ctx.tick,max((p.deadline for p in self.pp),default=ctx.tick))
        self.ops=tuple(op for op in model.opportunities(max(maxD,ctx.tick+2*model.calendar_period_ticks)) if op.start_tick>=ctx.tick)
        if ops_override is not None:self.ops=tuple(ops_override)
        self.depth=min(depth,len(self.ops));self.end=max(max(model.optimistic_delivery(o.end_tick) for o in self.ops[:self.depth]),min(maxD,self.ops[self.depth-1].start_tick+model.calendar_period_ticks))
        self.state=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery or -1) for p in self.pp)
        self.root=tuple(self.lookup[p.packet_id] for p in ctx.candidates)
        self.allowed=tuple(a for a,ok in zip(view.action_ids,view.legal_mask) if ok)
        self.n=tuple(sum(p.flow_id==v.contract.flow_id and ctx.tick<=p.deadline<=self.end for p in self.pp) for v in obs.flows)
        self.nodes=0

    @lru_cache(None)
    def h(self,k,state,j):
        p=self.pp[j];a,ready,ok,_=state[j];m=self.m
        if ok or a>=m.max_attempts:return 0,0
        def maximum(first):
            ans=0
            for l in range(first,len(self.ops)):
                op=self.ops[l]
                if op.start_tick<ready or m.pdu_bits(p.payload)>op.budget_bits or m.optimistic_delivery(op.end_tick)>p.deadline:continue
                count=1;nr=op.end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks
                if a+1<m.max_attempts and any(q.start_tick>=nr and m.pdu_bits(p.payload)<=q.budget_bits and m.optimistic_delivery(q.end_tick)<=p.deadline for q in self.ops[l+1:]):count=2
                ans=max(ans,count)
            return ans
        return maximum(k),maximum(k+1)

    def choices(self,k,state):
        m=self.m;op=self.ops[k]
        legal=self.root if k==0 else tuple(j for j,(p,(a,r,ok,_)) in enumerate(zip(self.pp,state)) if not ok and a<m.max_attempts and r<=op.start_tick and m.pdu_bits(p.payload)<=op.budget_bits and m.optimistic_delivery(op.end_tick)<=p.deadline)
        def tier(j):
            now,skip=self.h(k,state,j)
            return 0 if now>0 and skip==0 else 1 if now==2 and skip<2 else 2
        if not legal:return (None,)
        level=min(tier(j) for j in legal)
        return tuple(j for j in legal if tier(j)==level) if level<2 else (*legal,None)

    def successors(self,k,state,action):
        if action is None:return ((F(1),state),)
        op=self.ops[k];a,_,_,_=state[action];m=self.m;nr=op.end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks
        good,bad=list(state),list(state);good[action]=(a+1,nr,True,m.optimistic_delivery(op.end_tick));bad[action]=(a+1,nr,False,-1)
        return ((1-m.tb_failure_probability,tuple(good)),(m.tb_failure_probability,tuple(bad)))

    @lru_cache(None)
    def terminal(self,state):
        x=tuple(F(sum(ok and p.flow_id==fid for p,(_,_,ok,_) in zip(self.pp,state))) for fid in self.flows)
        miss=tuple(F(sum(p.flow_id==fid and self.ctx.tick<=p.deadline<=self.end and not ok for p,(_,_,ok,_) in zip(self.pp,state))) for fid in self.flows)
        us=[]
        for v,safe in zip(self.obs.flows,self.view.time_masks):
            if not safe:us.append(F(0));continue
            first=v.first_missed_deadline;cursor=self.ctx.tick;u=0;events=[]
            for p,(_,_,ok,d) in zip(self.pp,state):
                if p.flow_id!=v.contract.flow_id:continue
                if ok and self.ctx.tick<=d<=self.end:events.append((d,0))
                if not ok and self.ctx.tick<=p.deadline<=self.end:events.append((p.deadline,1))
            for t,kind in sorted(events):
                if first is not None:u+=max(0,t-max(cursor,first+v.contract.survival_ticks+1))
                cursor=t
                if kind==0:first=None
                elif first is None:first=t
            if first is not None:u+=max(0,self.end-max(cursor,first+v.contract.survival_ticks+1))
            us.append(F(u))
        return x,tuple(us),miss

    def payoff(self,state,objective):
        x,u,miss=self.terminal(state)
        if objective=='drift':return sum(v.Z*xi-(v.Y or 0)*ui/v.contract.period_ticks**2 for v,xi,ui in zip(self.obs.flows,x,u))
        if objective=='services':return sum(x)
        margins=[F(v.M+mi,v.N+ni)-v.contract.epsilon for v,mi,ni in zip(self.obs.flows,miss,self.n) if v.N+ni]
        if objective=='sla_excess':return -sum(max(F(0),b) for b in margins)/len(margins) if margins else F(0)
        if objective=='sla_satisfied':return F(sum(b<=0 for b in margins))
        raise ValueError(objective)

    def root_q(self,objective):
        @lru_cache(None)
        def best(k,state):
            self.nodes+=1
            if self.nodes>100000:raise ValueError('diagnostic DP state budget exceeded')
            if k==self.depth:return self.payoff(state,objective)
            return max(forced(k,state,a) for a in self.choices(k,state))
        def forced(k,state,a):return sum(p*best(k+1,s) for p,s in self.successors(k,state,a))
        return {self.pp[a].packet_id if a is not None else 'idle':forced(0,self.state,a) for a in self.choices(0,self.state)}

    def frozen_pressure_rule_value(self,objective,root_action):
        # Receding fixed H-EDF drift guidance with the ORIGINAL debt/timer and
        # fixed finite terminal boundary. This is NOT real future report/VQ
        # evolution, hence cannot be called actual full-episode policy value.
        @lru_cache(None)
        def edf(k,state):
            if k==self.depth:return self.payoff(state,'drift')
            choices=[a for a in self.choices(k,state) if a is not None]
            a=min(choices,key=lambda j:(self.pp[j].deadline,self.pp[j].packet_id)) if choices else None
            return sum(p*edf(k+1,s) for p,s in self.successors(k,state,a))
        @lru_cache(None)
        def visit(k,state):
            if k==self.depth:return self.payoff(state,objective)
            aa=self.choices(k,state)
            a=max(aa,key=lambda a:sum(p*edf(k+1,s) for p,s in self.successors(k,state,a)))
            return sum(p*visit(k+1,s) for p,s in self.successors(k,state,a))
        a=None if root_action=='idle' else self.lookup[root_action]
        return sum(p*visit(1,s) for p,s in self.successors(0,self.state,a))

    def moments(self):
        # Order X, U, per-flow signed Z cost, per-flow period-normalized Y cost.
        def target(state):
            x,u,miss=self.terminal(state)
            return (*x,*u,*(mi-v.contract.epsilon*ni for mi,v,ni in zip(miss,self.obs.flows,self.n)),
                *((ui-v.contract.eta_time*(self.end-self.ctx.tick))/v.contract.period_ticks if safe else F(0) for ui,v,safe in zip(u,self.obs.flows,self.view.time_masks)))
        @lru_cache(None)
        def follow(k,state):
            if k==self.depth:
                t=target(state);return t,tuple(v*v for v in t)
            aa=[a for a in self.choices(k,state) if a is not None]
            a=min(aa,key=lambda j:(self.pp[j].deadline,self.pp[j].packet_id)) if aa else None
            return forced(k,state,a)
        def forced(k,state,a):
            branches=[(p,follow(k+1,s)) for p,s in self.successors(k,state,a)]
            return tuple(tuple(sum(p*r[c][j] for p,r in branches) for j in range(4*len(self.flows))) for c in (0,1))
        return {self.pp[a].packet_id if a is not None else 'idle':forced(0,self.state,a) for a in (*self.root,None)}

    def expected_target(self,target):
        @lru_cache(None)
        def follow(k,state):
            if k==self.depth:return target(state)
            aa=[a for a in self.choices(k,state) if a is not None]
            a=min(aa,key=lambda j:(self.pp[j].deadline,self.pp[j].packet_id)) if aa else None
            return forced(k,state,a)
        def forced(k,state,a):return sum(p*follow(k+1,s) for p,s in self.successors(k,state,a))
        return {a:forced(0,self.state,None if a=='idle' else self.lookup[a]) for a in self.allowed}

    def unavailable_interval(self,state,flow,start,end):
        v=next(v for v in self.obs.flows if v.contract.flow_id==flow)
        first=v.first_missed_deadline;cursor=self.ctx.tick;result=0;events=[]
        for p,(_,_,ok,d) in zip(self.pp,state):
            if p.flow_id!=flow:continue
            if ok and self.ctx.tick<=d<=end:events.append((d,0))
            if not ok and self.ctx.tick<=p.deadline<=end:events.append((p.deadline,1))
        for t,kind in (*sorted(events),(end,2)):
            if first is not None:result+=max(0,t-max(cursor,start,first+v.contract.survival_ticks+1))
            cursor=t
            if kind==0:first=None
            elif kind==1 and first is None:first=t
        return F(result,v.contract.period_ticks)

    def analyse(self,chosen):
        qs={k:self.root_q(k) for k in ('drift','services','sla_excess','sla_satisfied')}
        if tuple(qs['drift'])!=self.allowed:raise ValueError('independent H choices differ')
        mo=self.moments();Fnum=len(self.flows)
        for a,x,u in zip(self.view.action_ids,self.view.X,self.view.U):
            if mo[a][0][:Fnum]!=x or mo[a][0][Fnum:2*Fnum]!=u:raise ValueError('independent expected services/time differ from O')
        legal=[mo[a] for a in self.allowed]
        zlev=[max(v[0][2*Fnum+j] for v in legal)-min(v[0][2*Fnum+j] for v in legal) for j in range(Fnum)]
        ylev=[max(v[0][3*Fnum+j] for v in legal)-min(v[0][3*Fnum+j] for v in legal) if safe or len(legal)==1 else None for j,safe in enumerate(self.view.time_masks)]
        variances={a:tuple(s-m*m for m,s in zip(t,ss)) for a,(t,ss) in mo.items() if a in self.allowed}
        rulevalue={k:self.frozen_pressure_rule_value(k,chosen) for k in qs}
        return dict(Q=qs,regret={k:max(v.values())-v[chosen] for k,v in qs.items()},frozen_pressure_rule_value=rulevalue,
            frozen_pressure_full_window_regret={k:max(qs[k].values())-rulevalue[k] for k in qs},leverage_Z=zlev,leverage_Y=ylev,moments=mo,
            branch_variance=variances,window_end=self.end,known_packets=[p.packet_id for p in self.pp],pending=self.view.pending_packet_ids,dp_nodes=self.nodes,
            time_unknown=[v.contract.flow_id for v,s in zip(self.obs.flows,self.view.time_masks) if v.contract.has_time and not s])
