"""Public two-window control and matched fixed-size feature interfaces.

Hypothetical ACK branches are model integration, never environment queries.
The planner forecasts no ungenerated event or periodic packet; this finite
current-workload horizon is disclosed and must not be called globally optimal.
"""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

from .runtime import (Ack, Sent, ServiceVQ, eligible, legal_actions, edf, settings)


class TwoWindowPlanner:
    def __init__(self, config):
        self.config = config
        self.vq = ServiceVQ(config)
        self.last_scores = ()

    def scores(self, obs, actions):
        c = self.config
        deadline = max((p.deadline for p in obs.packets), default=obs.tick)
        upcoming = tuple(o for o in c.opportunities(deadline) if o.start_tick > obs.tick)
        if not upcoming:
            return tuple(self.vq.value(obs,a) for a in actions)
        next_tick = min(o.start_tick for o in upcoming)
        next_ops = tuple(o for o in upcoming if o.start_tick == next_tick)
        ack_map = {(a.packet_id,a.attempt):a for a in obs.acks}
        pending = [s for s in obs.sent if (s.packet_id,s.attempt) not in ack_map]
        out = []
        for action in actions:
            extra = [Sent(pid,1+sum(s.packet_id==pid for s in obs.sent),obs.tick,op.end_tick,op.opportunity_id)
                     for op,pid in zip(obs.opportunities,action) if pid is not None]
            uncertain = pending + extra
            # Never branch on an outcome that would still be unobserved at t+1.
            if any(s.end+c.decode_ticks+c.feedback_ticks > next_tick for s in uncertain):
                raise ValueError('two-window planner requires ACK before next decision; no clairvoyant max')
            if 2**len(uncertain) > settings()['integration_budget']['probability_branch_limit']:
                raise ValueError('planner branch cap')
            score=F(0)
            for mask in product((False,True),repeat=len(uncertain)):
                weight=F(1)
                hypothetical=list(obs.acks)
                for success,s in zip(mask,uncertain):
                    weight *= 1-c.tb_failure_probability if success else c.tb_failure_probability
                    hypothetical.append(Ack(s.packet_id,s.attempt,s.end+c.decode_ticks+c.feedback_ticks,success))
                successor=replace(obs,tick=next_tick,sent=obs.sent+tuple(extra),
                                  acks=tuple(hypothetical),opportunities=next_ops)
                possible=legal_actions(successor,c)
                score += weight*max(self.vq.value(successor,a) for a in possible)
            out.append(score)
        return tuple(out)

    def __call__(self, obs, actions):
        self.last_scores=self.scores(obs,actions)
        best=max(self.last_scores)
        return edf(obs,tuple(a for a,s in zip(actions,self.last_scores) if s==best))


def packet_features(obs, config, mode):
    """Fixed eight channels per real packet for future equal-size encoders.

    A shared packet mask and flow/UE identifiers must be supplied to all arms.
    Both arms can compute these from identical immutable public raw history.
    No synthetic extra packet or undocumented candidate truncation is allowed.
    """
    if mode not in ('base','history','occupancy','VQ'):
        raise ValueError('unknown representation')
    vq=ServiceVQ(config)
    windows={r['packet_id']:r for r in vq.windows(obs)} if mode=='VQ' else {}
    known_jobs=vq.jobs(obs)
    batch_load={}
    for job,p in known_jobs:
        b=config.cqf_boundary(job[1])
        batch_load[b]=batch_load.get(b,F(0))+p
    result=[]
    ready={p.packet_id for p in eligible(obs,config)}
    for p in obs.packets:
        sent=[s for s in obs.sent if s.packet_id==p.packet_id]
        acks=[a for a in obs.acks if a.packet_id==p.packet_id]
        common=(F(obs.tick-p.generation,30720),F(p.deadline-obs.tick,30720),
                F(p.payload,20),F(len(sent),2))
        if mode=='base':
            extra=(F(0),)*4
        elif mode=='history':
            extra=(F(sum(a.success for a in acks)),F(sum(not a.success for a in acks)),
                   F(obs.tick-sent[-1].start,30720) if sent else F(0),F(p.packet_id in ready))
        elif mode=='occupancy':
            extra=(sum(batch_load.values(),F(0)),max(batch_load.values(),default=F(0)),
                   F(p.packet_id in ready),F(obs.tick-sent[-1].start,30720) if sent else F(0))
        else:
            row=windows[p.packet_id]
            first=row['first_optimistic_service']
            # Last feasible SERVICE boundary is quantized to the CQF calendar.
            last=config.cqf_phase_ticks+((row['last_service_boundary']-config.cqf_phase_ticks)//config.cqf_cycle_ticks)*config.cqf_cycle_ticks
            extra=(F(first-obs.tick,30720) if first is not None else F(-1),
                   F(last-obs.tick,30720),F(p.packet_id in ready),
                   batch_load.get(first,F(0)) if first is not None else F(0))
        result.append((p.packet_id,common+extra))
    return tuple(result)
