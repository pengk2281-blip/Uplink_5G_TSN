"""Causal analytical structure. No exact label or debt enters the graph."""
from dataclasses import replace
from fractions import Fraction as F
from .exact import ExactOpportunity,calendar_after

def calendar(model,ob,ct,override=None):
    pp=[p for p in ob.packets if p.route=='radio' and not p.feedback_pending]
    d=max(ct.tick,max((p.deadline for p in pp),default=ct.tick))
    return tuple(override) if override is not None else tuple(calendar_after(model,ct.tick,max(d,ct.tick+2*model.calendar_period_ticks)))

def graph(model,ob,ct,depth=4,override=None):
    ops=calendar(model,ob,ct,override)[:depth];n=len(ob.flows);ids={v.contract.flow_id:i for i,v in enumerate(ob.flows)}
    envelopes=[set() for _ in range(n)]
    for p in ob.packets:
        if p.feedback_pending or p.route!='radio' or p.acknowledged or p.attempts>=model.max_attempts:continue
        for k,q in enumerate(ops):
            if p.ready<=q.start_tick and model.pdu_bits(p.payload)<=q.budget_bits and model.optimistic_delivery(q.end_tick)<=p.deadline:
                envelopes[ids[p.flow_id]].add(k)
    direct=[[int(i!=j and bool(envelopes[i]&envelopes[j])) for j in range(n)] for i in range(n)]
    closure=[r[:] for r in direct]
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if i!=j and closure[i][k] and closure[k][j]:closure[i][j]=1
    return dict(direct=direct,closure=closure,envelopes=[sorted(e) for e in envelopes],
        edge_kind='shared public feasible UL occupancy; connected closure for indirect paths',CQF_collision_edges=0)

def terminal_boundary(features):
    return sum(f[9] for f in features['flows'])==0

def analytical(model,ob,ct,features,override=None):
    if not terminal_boundary(features):return None
    return ExactOpportunity(model).calculate(ob,ct,window_override=override,terminal_only=True)

def isolated(model,ob,ct,features,override=None):
    """Same accounting/calendar/root; each target-flow marginal in isolation."""
    ops=calendar(model,ob,ct,override);rows=[[] for a in features['action_ids']]
    for j,v in enumerate(ob.flows):
        ps=tuple(p for p in ob.packets if p.flow_id==v.contract.flow_id)
        cs=tuple(p for p in ct.candidates if p.flow_id==v.contract.flow_id)
        oo=replace(ob,packets=ps,candidate_ids=tuple(p.packet_id for p in cs))
        cc=replace(ct,candidates=cs)  # local_queue_packets is a count, not a DTO sequence
        out=ExactOpportunity(model).calculate(oo,cc,window_override=ops,end_override=features['end'])
        for a,pid in enumerate(features['action_ids']):
            ai=out.action_ids.index(pid) if pid in out.action_ids else out.action_ids.index('idle')
            rows[a].append((out.X[ai][j],out.U[ai][j]/v.contract.period))
    return tuple(tuple(r) for r in rows)

def coordinate_bounds(model,ob,ct,features):
    """Conservative deterministic bounds on probability-integrated X,U/T.

    A forced success contributes p_success, and cannot be undone. Initial ACKs
    are retained. Remaining-packet standalone attempt bounds are valid upper
    bounds even when shared contention makes simultaneous attainment impossible.
    """
    p=model.tb_failure_probability;result=[]
    for a,fid in enumerate(features['action_flow']):
        row=[]
        for i,v in enumerate(ob.flows):
            pp=[q for q in ob.packets if q.flow_id==v.contract.flow_id and not q.feedback_pending and q.route=='radio']
            ack=sum(q.acknowledged for q in pp);upper=F(ack)
            for q in pp:
                if q.acknowledged:continue
                remain=max(0,model.max_attempts-q.attempts)
                upper+=1-p**remain if remain else 0
            lower=F(ack)+(1-p if fid==i else 0)
            uupper=F(features['end']-ct.tick,v.contract.period) if features['time_masks'][i] else F(0)
            row.append(((lower,upper),(F(0),uupper)))
        result.append(row)
    return result

def certified_action(ob,features,bounds):
    intervals=[]
    for row in bounds:
        low=F(0);high=F(0)
        for v,((lx,ux),(lu,uu)) in zip(ob.flows,row):
            y=(v.Y or 0)/v.contract.period
            low+=v.Z*lx-y*uu;high+=v.Z*ux-y*lu
        intervals.append((low,high))
    legal=[a for a,k in enumerate(features['mask']) if k]
    if len(legal)==1:return legal[0],intervals
    winners=[a for a in legal if all(intervals[a][0]>intervals[b][1] for b in legal if b!=a)]
    return (winners[0] if winners else None),intervals
