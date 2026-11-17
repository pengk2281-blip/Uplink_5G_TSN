"""Lossless diagnostic successor; never replaces the frozen production O.

Public CQF/calendar tables and per-packet H cache. Integer probability
numerators are combined at a common denominator q**depth. Idle advances a
stage by multiplying its numerator by q; thus no probability is approximated.
"""
from fractions import Fraction as F
from dataclasses import replace
from functools import lru_cache
from time import perf_counter_ns
from r20_6g_tsn.structured_rl.opportunity import OpportunityView,OpportunityBudgetError
from r20_6g_tsn.structured_rl.contracts import load_settings

def calendar_after(model,tick,last):
    """Same public IDs/resources; do not regenerate cycles before current tick."""
    for cycle in range(tick//model.calendar_period_ticks,last//model.calendar_period_ticks+1):
        offset=cycle*model.calendar_period_ticks
        for w in model.windows:
            start=offset+w.start_tick
            if tick<=start<=last:
                yield replace(w,opportunity_id=f'{cycle}:{w.opportunity_id}',start_tick=start,end_tick=offset+w.end_tick)

class ExactOpportunity:
    def __init__(self,model,settings=None):
        self.model=model;self.settings=settings or load_settings();self.profile={}

    def calculate(self,ob,ct,*,window_override=None,terminal_only=False,end_override=None):
        begin=perf_counter_ns();m=self.model;lim=self.settings['opportunity'];clock={}
        if ob.tick!=ct.tick:raise ValueError('stale observation')
        if any(p.generation>ct.tick for p in ob.packets):raise ValueError('future packet')
        if any(f.tick>ct.tick for f in ct.feedback_history):raise ValueError('future feedback')
        if len(ct.candidates)>lim['max_candidates'] or len(ob.packets)>lim['max_known_active_packets']:
            raise OpportunityBudgetError('candidate/active budget')
        if ct.candidates and any(p.route=='gateway' for p in ob.packets):raise ValueError('mixed CQF contention')
        pending=tuple(p.packet_id for p in ob.packets if p.feedback_pending)
        pp=tuple(p for p in ob.packets if not p.feedback_pending and p.route=='radio')
        flows=tuple(v.contract.flow_id for v in ob.flows);nf=len(flows);fi={v:i for i,v in enumerate(flows)}
        owner=tuple(fi[p.flow_id] for p in pp);bits=tuple(m.pdu_bits(p.payload) for p in pp)
        maxD=max(ct.tick,max((p.deadline for p in pp),default=ct.tick))
        ops=tuple(calendar_after(m,ct.tick,max(maxD,ct.tick+2*m.calendar_period_ticks)))
        if window_override is not None:ops=tuple(window_override)
        if len(ops)>lim['max_H_windows']:raise OpportunityBudgetError('H calendar budget')
        if not ops or ops[0].start_tick!=ct.tick:raise ValueError('not a public UL')
        if ct.end_tick!=ops[0].end_tick or ct.budget_bits!=ops[0].budget_bits:raise ValueError('current resource mismatch')
        for a,b in zip(ops,ops[1:]):
            d=a.end_tick-a.start_tick
            if a.end_tick+m.decode_ticks+m.feedback_ticks>b.start_tick or d+m.decode_ticks+m.forwarding_ticks+2*m.cqf_cycle_ticks>b.start_tick-a.start_tick:
                raise ValueError('overlapping feedback/CQF window')
        depth=min(lim['depth'],len(ops));initial=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery or -1) for p in pp)
        ids={p.packet_id:j for j,p in enumerate(pp)};root=tuple(ids[c.packet_id] for c in ct.candidates if c.packet_id in ids)
        if len(root)!=len(ct.candidates):raise ValueError('pending candidate')
        clock['state_calendar']=perf_counter_ns()-begin;t=perf_counter_ns()
        delivery=tuple(m.optimistic_delivery(q.end_tick) for q in ops)
        nextready=tuple(q.end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks for q in ops)
        end=max(max(delivery[:depth]),min(maxD,ops[depth-1].start_tick+m.calendar_period_ticks))
        if end_override is not None:end=end_override  # isolated diagnostic, common accounting window
        eligible=tuple(tuple(k for k,q in enumerate(ops) if bits[j]<=q.budget_bits and delivery[k]<=p.deadline) for j,p in enumerate(pp))
        retry=tuple({k:any(l>k and ops[l].start_tick>=nextready[k] for l in ee) for k in ee} for ee in eligible)
        clock['CQF_eligibility']=perf_counter_ns()-t;t=perf_counter_ns()
        @lru_cache(None)
        def h(k,j,a,ready,ok):
            if ok or a>=m.max_attempts:return (0,0)
            def best(first):
                return max((2 if a+1<m.max_attempts and retry[j][l] else 1 for l in eligible[j] if l>=first and ops[l].start_tick>=ready),default=0)
            return best(k),best(k+1)
        def legal(k,state):
            return tuple(j for j,(a,ready,ok,_) in enumerate(state) if not ok and a<m.max_attempts and ready<=ops[k].start_tick and k in eligible[j])
        def protected(k,state,candidates=None):
            cc=legal(k,state) if candidates is None else candidates
            if not cc:return (None,)
            levels=[]
            for j in cc:
                a,r,o,_=state[j];now,skip=h(k,j,a,r,o)
                levels.append(0 if now>0 and skip==0 else 1 if now==2 and skip<2 else 2)
            level=min(levels)
            return tuple(j for j,l in zip(cc,levels) if l==level) if level<2 else (*cc,None)
        H=tuple(h(0,j,*initial[j][:3]) for j in root)+((0,0),)
        if len(set(root))!=len(root) or any(j not in legal(0,initial) for j in root):raise ValueError('invalid physical candidate')
        allowed=protected(0,initial,root)
        if terminal_only and any(h(0,j,*st[:3])[1] for j,st in enumerate(initial)):
            raise ValueError('terminal-only boundary precondition fails')
        time_masks=tuple(v.contract.has_time and v.time_opportunity_safe and not any(p.flow_id==v.contract.flow_id and p.feedback_pending for p in ob.packets) for v in ob.flows)
        clock['root_H']=perf_counter_ns()-t
        terminal_ns=0;selection_ns=0;branch_ns=0;aggregate_ns=0;nodes=0;branches=0
        flowpacket=tuple(tuple(j for j,i in enumerate(owner) if i==f) for f in range(nf))
        @lru_cache(None)
        def terminal(state):
            nonlocal terminal_ns
            t=perf_counter_ns();x=[0]*nf;u=[0]*nf
            for j,(_,_,ok,_) in enumerate(state):x[owner[j]]+=int(ok)
            for i,(view,safe) in enumerate(zip(ob.flows,time_masks)):
                if not safe:continue
                first=view.first_missed_deadline;cursor=ct.tick;events=[];total=0
                for j in flowpacket[i]:
                    p=pp[j];_,_,ok,d=state[j]
                    if ok and ct.tick<=d<=end:events.append((d,0))
                    if ct.tick<=p.deadline<=end and not ok:events.append((p.deadline,1))
                for stamp,kind in sorted(events):
                    if first is not None:total+=max(0,stamp-max(cursor,first+view.contract.survival_ticks+1))
                    cursor=stamp
                    if kind==0:first=None
                    elif first is None:first=stamp
                if first is not None:total+=max(0,end-max(cursor,first+view.contract.survival_ticks+1))
                u[i]=total
            terminal_ns+=perf_counter_ns()-t
            return tuple(x+u)
        probability=m.tb_failure_probability;den=probability.denominator;badn=probability.numerator;goodn=den-badn
        @lru_cache(None)
        def follow(k,state):
            nonlocal nodes,selection_ns
            nodes+=1
            if nodes>lim['max_nodes']:raise OpportunityBudgetError('rollout node budget')
            if k==depth:return terminal(state)
            t=perf_counter_ns();choices=[j for j in protected(k,state) if j is not None]
            action=min(choices,key=lambda j:(pp[j].deadline,pp[j].packet_id)) if choices else None
            selection_ns+=perf_counter_ns()-t
            return forced(k,state,action)
        @lru_cache(None)
        def forced(k,state,action):
            nonlocal branches,branch_ns,aggregate_ns
            if action is None:
                v=follow(k+1,state);t=perf_counter_ns();v=tuple(den*x for x in v);aggregate_ns+=perf_counter_ns()-t;return v
            branches+=2;t=perf_counter_ns();a=state[action][0];good=list(state);bad=list(state)
            good[action]=(a+1,nextready[k],True,delivery[k]);bad[action]=(a+1,nextready[k],False,-1)
            good,bad=tuple(good),tuple(bad);branch_ns+=perf_counter_ns()-t
            if terminal_only:
                # No known packet can be served later. Account ALL known deadlines.
                gx,bx=terminal(good),terminal(bad);factor=den**(depth-k-1)
            else:gx,bx=follow(k+1,good),follow(k+1,bad);factor=1
            t=perf_counter_ns();v=tuple(factor*(goodn*x+badn*y) for x,y in zip(gx,bx));aggregate_ns+=perf_counter_ns()-t;return v
        t=perf_counter_ns();options=(*root,None)
        raw=[]
        for a in options:
            if terminal_only and a is None:raw.append(tuple(x*den**depth for x in terminal(initial)))
            else:raw.append(forced(0,initial,a))
        clock['rollout_total']=perf_counter_ns()-t
        t=perf_counter_ns();divisor=den**depth
        X=tuple(tuple(F(v,divisor) for v in row[:nf]) for row in raw)
        U=tuple(tuple(F(v,divisor) for v in row[nf:]) for row in raw)
        dx=tuple(tuple(x-y for x,y in zip(row,X[-1])) for row in X);du=tuple(tuple(x-y for x,y in zip(row,U[-1])) for row in U)
        clock['final_fraction_vectors']=perf_counter_ns()-t
        clock.update(terminal_time=terminal_ns,policy_H_selection=selection_ns,TB_retry_state=branch_ns,integer_aggregation=aggregate_ns)
        clock['runtime_cache_overhead']=clock['rollout_total']-terminal_ns-selection_ns-branch_ns-aggregate_ns
        self.profile=dict(exclusive_ns={k:v for k,v in clock.items() if k!='rollout_total'},rollout_ns=clock['rollout_total'],
            H_cache=h.cache_info()._asdict(),follow_cache=follow.cache_info()._asdict(),terminal_cache=terminal.cache_info()._asdict(),probability_denominator=divisor)
        return OpportunityView(tuple(pp[j].packet_id if j is not None else 'idle' for j in options),tuple(a in allowed for a in options),flows,X,U,dx,du,H,time_masks,nodes,branches,depth,perf_counter_ns()-begin,pending)

def identical(a,b):
    return all(getattr(a,k)==getattr(b,k) for k in ('action_ids','legal_mask','flow_ids','X','U','delta_X','delta_U','H','time_masks','depth','pending_packet_ids'))
