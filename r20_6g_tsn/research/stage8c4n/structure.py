"""Standalone public H and conservative dominance; no exact-O call."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import log1p
from ..stage8c4g.exact import calendar_after
from ...structured_rl.contracts import load_settings

@dataclass(frozen=True)
class SafetyView:
    actions: tuple
    H: tuple
    h_mask: tuple
    mask: tuple
    time_masks: tuple
    critical: bool
    dominance: int | None
    end: int

def safety(model, obs, ctx, *, use_dominance=True):
    lim = load_settings()['opportunity']
    if obs.tick != ctx.tick or any(f.tick > ctx.tick for f in ctx.feedback_history):
        raise ValueError('stale/future public state')
    if len(ctx.candidates)>lim['max_candidates'] or len(obs.packets)>lim['max_known_active_packets']:
        raise ValueError('frozen candidate budget')
    if any(p.route != 'radio' for p in obs.packets): raise ValueError('unsupported contention')
    pp = [p for p in obs.packets if not p.feedback_pending]
    maxd = max(ctx.tick, max((p.deadline for p in pp), default=ctx.tick))
    ops = tuple(calendar_after(model, ctx.tick, max(maxd,ctx.tick+2*model.calendar_period_ticks)))
    if len(ops)>lim['max_H_windows'] or not ops or ops[0].start_tick != ctx.tick:
        raise ValueError('public H calendar scope')
    if (ctx.end_tick, ctx.budget_bits)!=(ops[0].end_tick, ops[0].budget_bits):
        raise ValueError('current resource mismatch')
    for a,b in zip(ops,ops[1:]):
        if (a.end_tick+model.decode_ticks+model.feedback_ticks>b.start_tick or
            a.end_tick-a.start_tick+model.decode_ticks+model.forwarding_ticks+2*model.cqf_cycle_ticks>b.start_tick-a.start_tick):
            raise ValueError('overlapping frozen feedback/CQF scope')
    delivery = [model.optimistic_delivery(q.end_tick) for q in ops]
    ready = [q.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks for q in ops]
    h = {}
    for p in pp:
        eligible = [k for k,q in enumerate(ops) if q.start_tick>=p.ready and
                    model.pdu_bits(p.payload)<=q.budget_bits and delivery[k]<=p.deadline]
        def best(skip):
            if p.acknowledged or p.attempts>=model.max_attempts: return 0
            return max((2 if p.attempts+1<model.max_attempts and
                        any(l>k and ops[l].start_tick>=ready[k] for l in eligible) else 1
                        for k in eligible if k>=skip), default=0)
        h[p.packet_id] = (best(0), best(1))
    actions = tuple(p.packet_id for p in ctx.candidates)+('idle',)
    lookup = {p.packet_id:p for p in pp}
    for c in ctx.candidates:
        p = lookup.get(c.packet_id)
        if p is None or p.acknowledged or p.attempts>=model.max_attempts or p.ready>ctx.tick or not h[p.packet_id][0]:
            raise ValueError('illegal physical candidate')
    hh = tuple(h[a] for a in actions[:-1])+((0,0),)
    levels = [0 if n>0 and sk==0 else 1 if n==2 and sk<2 else 2 for n,sk in hh[:-1]]
    level = min(levels, default=2)
    hm = tuple(l==level if level<2 else True for l in levels)+(level==2,)
    tm = tuple(v.contract.has_time and v.time_opportunity_safe and
               not any(p.flow_id==v.contract.flow_id and p.feedback_pending for p in obs.packets)
               for v in obs.flows)
    depth = min(4,len(ops))
    end = max(max(delivery[:depth]), min(maxd,ops[depth-1].start_tick+model.calendar_period_ticks))
    winner = None
    # Bounds on X and U, followed by the identical Z X - Y U/T^2 contraction.
    # Upper standalone attempt success is conservative under joint contention.
    if use_dominance and sum(hm)>1:
        intervals = []
        for a in actions:
            low = high = F(0)
            fid = lookup[a].flow_id if a!='idle' else None
            for v,safe in zip(obs.flows,tm):
                fp = [p for p in pp if p.flow_id==v.contract.flow_id]
                ack = sum(p.acknowledged for p in fp)
                lower = F(ack)+(1-model.tb_failure_probability if fid==v.contract.flow_id else 0)
                upper = F(ack)+sum((1-model.tb_failure_probability**max(0,model.max_attempts-p.attempts)
                                    for p in fp if not p.acknowledged and h[p.packet_id][0]), F(0))
                low += v.Z*lower-(v.Y*(end-ctx.tick)/v.contract.period**2 if safe else 0)
                high += v.Z*upper
            intervals.append((low,high))
        allowed = [j for j,k in enumerate(hm) if k]
        winners = [j for j in allowed if all(intervals[j][0]>intervals[k][1] for k in allowed if k!=j)]
        if winners: winner = winners[0]
    mask = tuple(j==winner for j in range(len(actions))) if winner is not None else hm
    return SafetyView(actions,hh,hm,mask,tm,level<2 or winner is not None or sum(mask)==1,winner,end)

def features(model, obs, ctx, view, variant):
    pp = {p.packet_id:p for p in obs.packets}; flows = {v.contract.flow_id:v for v in obs.flows}
    guided = variant not in ('B1','B2')
    rows = []
    for j,a in enumerate(view.actions):
        p = pp.get(a); v = flows[p.flow_id] if p else None
        T = v.contract.period if v else model.calendar_period_ticks
        physical = [int(p is None),int(v is not None and v.contract.has_time),
            (ctx.tick-p.generation)/model.ticks_per_ms if p else 0,
            (p.deadline-ctx.tick)/model.ticks_per_ms if p else 0,
            (p.ready-ctx.tick)/model.ticks_per_ms if p else 0,p.attempts/2 if p else 0,
            (ctx.end_tick-ctx.tick)/model.ticks_per_ms,model.pdu_bits(p.payload)/ctx.budget_bits if p else 0,
            (model.optimistic_delivery(ctx.end_tick)-ctx.tick)/model.ticks_per_ms,
            (ctx.tick-model.cqf_phase_ticks)%model.cqf_cycle_ticks/model.cqf_cycle_ticks,
            ctx.tick%model.calendar_period_ticks/model.calendar_period_ticks,
            obs.local_queue_count/16,len(ctx.candidates)/8,len(obs.packets)/16,
            T/model.ticks_per_ms,float(v.contract.epsilon) if v else 0,
            view.H[j][0]/2 if variant!='B1' else 0,view.H[j][1]/2 if variant!='B1' else 0]
        z = float(v.Z) if v else 0; y = float(v.Y/T) if v and v.Y is not None else 0
        extra = [z/(1+z),log1p(z)/8,y/(1+y),log1p(y)/8,
            int(v is not None and v.Y is not None),int(v is not None and view.time_masks[obs.flows.index(v)]),
            min(16,(ctx.tick-v.first_missed_deadline)/T)/16 if v and v.first_missed_deadline is not None else 0,
            min(16,(ctx.tick-v.watermark)/T)/16 if v else 0,
            float(v.contract.epsilon-F(v.M,v.N)) if v and v.N else 0]
        rows.append(physical+(extra if guided else [0.]*9))
    mask = (True,)*len(rows) if variant=='B1' else view.h_mask if variant=='B2' else view.mask
    return rows, mask

def vq_target(obs, ctx, view):
    flows = {v.contract.flow_id:v for v in obs.flows}; pp = {p.packet_id:p for p in ctx.candidates}
    scores = []
    for a in view.actions:
        if a=='idle': scores.append(F(0)); continue
        v = flows[pp[a].flow_id]; safe = view.time_masks[obs.flows.index(v)]
        scores.append(v.Z+(v.Y/v.contract.period if safe else 0))
    return label(view, ctx, scores)

def label(view, ctx, scores):
    legal = [j for j,ok in enumerate(view.mask) if ok]
    pp = {p.packet_id:p for p in ctx.candidates}
    best = min(legal,key=lambda j:(-scores[j],pp[view.actions[j]].deadline_tick if view.actions[j]!='idle' else 10**30,view.actions[j]))
    values = sorted((scores[j] for j in legal),reverse=True)
    gap = values[0]-values[1] if len(values)>1 else F(0)
    region = 'critical' if view.critical else 'high-confidence' if gap>F(1,20) else 'free'
    return best, (1. if region!='free' else .1), region, gap

def signature(obs, ctx, view):
    bins = (0.,.1,1.,5.,20.)
    debtbin = sum(float(max((v.Z for v in obs.flows),default=0))>b for b in bins)
    return str((len(ctx.candidates),sum(view.h_mask),debtbin,
                sum(v.first_missed_deadline is not None for v in obs.flows),
                tuple(sorted(p.attempt_count for p in ctx.candidates))))
