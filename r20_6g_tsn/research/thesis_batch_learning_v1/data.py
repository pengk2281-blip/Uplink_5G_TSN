"""Isolated future scenario factory and shared public periodic forecasts."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import math

from ..thesis_batch_service_v1.runtime import (ROOT, PublicPacket, Ack, Sent,
    ServiceVQ, legal_actions, edf, periodic_fixture, settings as base_settings)

SPEC_PATH=ROOT/'configs/thesis_batch_learning_v1.json'


def spec():
    return json.loads(SPEC_PATH.read_text(encoding='utf-8'))


def digest(*keys):
    return hashlib.sha256('|'.join(map(str,('THESIS_BATCH_LEARNING_V1',)+keys)).encode('utf-8')).digest()


def uniform(*keys):
    n=int.from_bytes(digest(*keys),'big') >> (256-53)
    return (n+0.5)/(2**53)


def scenario(namespace, session_id):
    """Called only by the explicit future execution path, never by preflight."""
    ids=spec()['datasets']
    allowed=(sum(ids['train_ids_by_seed'].values(),[]) if namespace=='train'
             else ids.get(namespace+'_ids',[]))
    if session_id not in allowed:
        raise ValueError('session outside frozen namespace')
    base=base_settings()
    t,arrivals,index=0,[],0
    while True:
        interval=base['flows'][-1]['minimum_interval']+math.ceil(
            -base['flows'][-1]['exponential_mean']*math.log1p(-uniform(namespace,session_id,'arrival',index)))
        t+=interval
        if t>=base['generation_horizon_ticks']:
            break
        arrivals.append(t);index+=1
    packets=periodic_fixture(event_ticks=tuple(arrivals))
    outcomes={p.packet_id:tuple(int.from_bytes(digest(namespace,session_id,'decode',p.packet_id,a),'big')*10 >= 2**256
                               for a in (1,2)) for p in packets}
    return packets,outcomes


def next_opportunities(obs,config):
    horizon=max((p.deadline for p in obs.packets),default=obs.tick)
    future=tuple(o for o in config.opportunities(horizon) if o.start_tick>obs.tick)
    if not future:
        return ()
    start=min(o.start_tick for o in future)
    return tuple(o for o in future if o.start_tick==start)


def registered_arrivals(obs,tick):
    """Only deterministic periodic registrations, never future E1 triggers."""
    known={p.packet_id for p in obs.packets}
    future=[]
    base=base_settings()
    for flow in base['flows']:
        if flow['kind']=='independent_process_event':
            continue
        for i,g in enumerate(range(flow['phase'],base['generation_horizon_ticks'],flow['period'])):
            pid=f"{flow['id']}:{i:04d}"
            if obs.tick<g<=tick and pid not in known:
                future.append(PublicPacket(pid,flow['id'],flow['ue'],g,g+flow['deadline'],flow['payload']))
    return tuple(future)


def shared_forecast(obs,config):
    upcoming=next_opportunities(obs,config)
    next_tick=upcoming[0].start_tick if upcoming else obs.tick
    future=registered_arrivals(obs,next_tick)
    counts=[sum(p.flow_id==flow for p in future) for flow in ('A0','A1','B0','B1')]
    last=max((p.generation for p in obs.packets if p.flow_id=='E1'),default=0)
    event=base_settings()['flows'][-1]
    exposure=max(0,next_tick-max(obs.tick,last+event['minimum_interval']))
    hazard=1-math.exp(-exposure/event['exponential_mean'])
    return (F(next_tick-obs.tick,30720),F(obs.tick%122880,122880),*map(F,counts),
            hazard,F((obs.tick-config.cqf_phase_ticks)%config.cqf_cycle_ticks,config.cqf_cycle_ticks))


class ForecastPlanner:
    """Two-window expectation with the same public registrations as the actor.

    The arrival-law forecast is public to every method; this finite controller
    predicts the registered periodic packets, not realized future event times.
    """
    def __init__(self,config):
        self.config=config
        self.vq=ServiceVQ(config)

    def scores(self,obs,actions):
        c=self.config
        upcoming=next_opportunities(obs,c)
        if not upcoming:
            return tuple(self.vq.value(obs,a) for a in actions)
        tick=upcoming[0].start_tick
        future=registered_arrivals(obs,tick)
        ack_keys={(a.packet_id,a.attempt) for a in obs.acks}
        pending=[s for s in obs.sent if (s.packet_id,s.attempt) not in ack_keys]
        scores=[]
        for action in actions:
            extra=tuple(Sent(pid,1+sum(s.packet_id==pid for s in obs.sent),obs.tick,op.end_tick,op.opportunity_id)
                        for op,pid in zip(obs.opportunities,action) if pid is not None)
            uncertain=pending+list(extra)
            if any(s.end+c.decode_ticks+c.feedback_ticks>tick for s in uncertain):
                raise ValueError('cannot maximize over feedback unavailable at next decision')
            if 2**len(uncertain)>base_settings()['integration_budget']['probability_branch_limit']:
                raise ValueError('planner branch budget')
            total=F(0)
            for mask in product((False,True),repeat=len(uncertain)):
                weight=F(1);acks=list(obs.acks)
                for success,s in zip(mask,uncertain):
                    weight*=1-c.tb_failure_probability if success else c.tb_failure_probability
                    acks.append(Ack(s.packet_id,s.attempt,s.end+c.decode_ticks+c.feedback_ticks,success))
                successor=replace(obs,tick=tick,packets=obs.packets+future,sent=obs.sent+extra,
                                  acks=tuple(acks),opportunities=upcoming)
                total+=weight*max(self.vq.value(successor,a) for a in legal_actions(successor,c))
            scores.append(total)
        return tuple(scores)

    def __call__(self,obs,actions):
        scores=self.scores(obs,actions)
        top=max(scores)
        return edf(obs,tuple(a for a,s in zip(actions,scores) if s==top))
