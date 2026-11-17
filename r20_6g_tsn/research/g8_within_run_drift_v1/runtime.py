from dataclasses import asdict,replace
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
from ..g8_drift_sensitivity_v1 import core as drift
from ..g8_public_contract_rule_v1 import run as ec
from ..g8_three_arm_mvp_v1.core import plain,read
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4n.structure import safety
from ..stage8c4j.runtime import metrics
from ..stage8c4.common import public_scenario
from ..g8_legal_choice_review_v1.run import from_packets
from ...model.config import load_model_config
from ...model.radio_service import DeterministicOutcomes
from ...model.event_engine import EventType
from ...baselines.base_scheduler import choose


def probability(profile,tick,resolution):
    if profile=='flat':return F(1,10)
    if profile=='abrupt':return F(1,10) if tick<32*resolution else F(1,5)
    assert profile=='gradual'
    return F(1,10)+F(min(max(0,tick-16*resolution),32*resolution),320*resolution)


class ClockOutcomes(DeterministicOutcomes):
    def __init__(self,placeholder,coordinates,profile,resolution):
        super().__init__(placeholder);self.coordinates=coordinates;self.profile=profile;self.resolution=resolution
        self.tx_clock=self.decode_clock=None;self.events=[]
    def decode(self,pid,attempt):
        assert self.tx_clock is not None and self.decode_clock>=self.tx_clock
        assert attempt==self.consumed.get(pid,0)+1
        p=probability(self.profile,self.tx_clock,self.resolution);u=self.coordinates[pid][attempt-1]
        success=u>=(2**64*p.numerator)//p.denominator;self.consumed[pid]=attempt
        self.events.append(dict(packet_id=pid,attempt=attempt,tx_start=self.tx_clock,decode_tick=self.decode_clock,
            private_uniform64=u,true_probability=str(p),success=success))
        return success


class Simulator(LeanReportedSimulator):
    def _handle(self,event):
        if event.kind==EventType.DECODE_COMPLETE:
            attempt=self.packets[event.packet_id].attempts[-1]
            self.outcomes.tx_clock=attempt.tx_start_tick;self.outcomes.decode_clock=event.tick
        return super()._handle(event)


def ec_choice(model,obs,ctx):
    view=safety(model,obs,ctx,use_dominance=False)
    allowed=[a for a,ok in zip(view.actions,view.h_mask) if ok]
    if len(allowed)==1:return allowed[0],None
    d=ec.calculate(model,obs,ctx);vv,_=ec.costs(obs,d)
    return ec.select(obs,ctx,d,vv),list(map(str,vv))


class Scheduler:
    name='within-run probability diagnosis'
    complexity='four-opportunity EC / released ACK estimator / frozen BC'
    def __init__(self,observer,nominal,method,config,policy=None):
        self.observer,self.nominal,self.method=observer,nominal,method;self.rows=[];self.states=[]
        self.estimator=drift.Estimator(config)
        self.inner=drift.Scheduler(observer,nominal,'C'+method[2:],config,policy) if method.startswith('BC') else None
    def select(self,ctx):
        if self.inner:
            result=self.inner.select(ctx);obs,_=self.inner.states[-1]
            estimate=self.inner.logs[-1]['estimate'];p_hat=F(estimate['numerator'],estimate['denominator'])
            action=self.inner.logs[-1]['action'];cost=None;p_used=None
        else:
            obs=self.observer.refresh(ctx);p_hat,estimate=self.estimator.observe(ctx)
            p_used=p_hat if self.method=='EC_ACK' else F(1,10)
            action,cost=ec_choice(replace(self.nominal,tb_failure_probability=p_used),obs,ctx)
            result=choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),self.method)
        view=safety(self.nominal,obs,ctx,use_dominance=False)
        self.rows.append(dict(tick=ctx.tick,action=action,actions=view.actions,H=view.H,H_legal=view.h_mask,
            observation=ec.rational(asdict(obs)),context=ec.rational(asdict(ctx)),estimate=estimate,
            probability_used=str(p_used) if p_used is not None else None,estimated_probability=str(p_hat),
            expected_cohort_costs=cost))
        self.states.append((obs,ctx))
        return result


def trial(bundle,profile,method,policy=None):
    nominal=load_model_config(require_verified_gates=False);tape=bundle['worlds']['1/10']
    cc,pp=public_scenario(tape);sim=Simulator(nominal,cc,tape['private_TB_outcomes'],horizon=tape['horizon_ticks'])
    sim.outcomes=ClockOutcomes(tape['private_TB_outcomes'],bundle['private_uniform64'],profile,nominal.ticks_per_ms)
    sim.observer.model=nominal
    sim.scheduler=Scheduler(sim.observer,nominal,method,read(drift.CONFIG),policy);sim.add_trace(pp)
    start=monotonic()
    with (patch.object(ec.JointOpportunity,'calculate',side_effect=AssertionError('online oracle access')),
          patch.object(ec.OptimizedJointOpportunity,'calculate',side_effect=AssertionError('online teacher access')),
          patch.object(ec.ExactOpportunity,'calculate',side_effect=AssertionError('online teacher access'))):sim.run()
    packets=[dict(packet_id=p.packet_id,flow=p.flow_id,generation=p.generation_tick,deadline=p.deadline_tick,
        delivery=p.delivery_tick,on_time=p.on_time,delivered=p.delivered,failure_reason=p.failure_reason) for p in sim.packets.values()]
    tr=dict(profile=profile,method=method,metrics=plain(metrics(sim)),packet_outcomes=packets,actions=sim.scheduler.rows,
        actual_decodes=sim.outcomes.events,radio_attempts=[dict(packet_id=p.packet_id,**asdict(a)) for p in sim.packets.values() for a in p.attempts],
        full_FLUSH=True,decisions=len(sim.scheduler.rows),probability_definition='true p at actual TX start',
        nominal_probability='1/10',online_reference_calls=0,seconds=monotonic()-start)
    assert len(sim.scheduler.rows)==128 and sim.transitions.transitions[-1]['terminal']
    assert len(tr['actual_decodes'])==sum(len(p.attempts) for p in sim.packets.values())
    from_packets(packets,tr['metrics'])
    return sim,tr
