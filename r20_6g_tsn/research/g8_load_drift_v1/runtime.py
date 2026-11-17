from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction as F
from time import monotonic, perf_counter_ns
from unittest.mock import patch
from ..g8_public_arrival_lookahead_v1 import model as am
from ..g8_public_contract_rule_v1 import run as ec
from ..g8_three_arm_mvp_v1.core import plain
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_within_run_drift_v1.runtime import ec_choice
from ..stage8c4g.exact import calendar_after
from ..stage8c4n.structure import safety
from ...model.config import load_model_config
from ...model.radio_service import DeterministicOutcomes
from ...baselines.base_scheduler import choose

METHODS=('history','recent','oracle','EC4')


def scenario(base,static=False):
    model=load_model_config(require_verified_gates=False);cc,_=ec.public_scenario(base)
    contracts={c.flow_id:c for c in cc};groups=defaultdict(list)
    for p in base['packets']:groups[p['flow_id'],p['generation_tick']%contracts[p['flow_id']].period].append(p)
    pp=[]
    for group in groups.values():
        for j,p in enumerate(sorted(group,key=lambda q:(q['generation_tick'],q['packet_id']))):
            if j%2==0 or (not static and p['generation_tick']>=32*model.ticks_per_ms):pp.append(p)
    pp.sort(key=lambda p:(p['generation_tick'],p['packet_id']))
    return dict(base,id='development/load_drift_v1',packets=pp,
        private_TB_outcomes={p['packet_id']:base['private_TB_outcomes'][p['packet_id']] for p in pp},
        classification='development only; single load increase, no G8 certification')


def metadata(packets):
    return [dict(flow_id=p['flow_id'],generation=p['generation_tick'],
                 deadline=p['generation_tick']+p['deadline_duration_ticks'],payload=p['payload_bytes']) for p in packets]


def forecast(history,flows,now,last,horizon,method,future=None):
    assert all(q['generation']<=now for q in history),'future metadata in causal history'
    assert len({q['packet_id'] for q in history})==len(history)
    if now<24*30720:method='history'
    cc={v.contract.flow_id:v.contract for v in flows};sources=[]
    if method=='oracle':
        assert future is not None
        pp=[dict(q) for q in future if now<q['generation']<=last and q['generation']<horizon]
    elif method=='history':pp,sources=am.predict(history,flows,now,last)
    else:
        assert method=='recent';groups=defaultdict(list);pp=[]
        for q in history:groups[q['flow_id'],q['generation']%cc[q['flow_id']].period].append(q['generation'])
        for (fid,residue),stamps in sorted(groups.items()):
            stamps=sorted(stamps)
            if len(stamps)<2:continue
            gap=stamps[-1]-stamps[-2];assert gap>0
            c=cc[fid];g=stamps[-1]+gap
            sources.append(dict(flow=fid,residue=residue,observations=stamps[-2:],interval=gap))
            while g<=last:
                assert g>now
                pp.append(dict(flow_id=fid,generation=g,deadline=g+c.deadline,payload=c.payload));g+=gap
    pp=[dict(q) for q in pp if q['generation']<horizon]
    pp.sort(key=lambda q:(q['generation'],q['flow_id']))
    for q in pp:q['packet_id']=f"forecast/{q['flow_id']}/{q['generation']}"
    assert len({q['packet_id'] for q in pp})==len(pp)
    assert all(now<q['generation']<=last for q in pp)
    return pp,sources


def problem(model,obs,ctx,history,horizon,method,future=None):
    bare=am.Lookahead(model,obs,ctx,[],8,False);last=bare.ops[7].start_tick
    ff,sources=forecast(history,obs.flows,ctx.tick,last,horizon,method,future)
    with patch.object(am,'predict',return_value=(ff,sources)):
        result=am.Lookahead(model,obs,ctx,[],8,True)
    return result


class LoggedOutcomes(DeterministicOutcomes):
    def __init__(self,outcomes):super().__init__(outcomes);self.events=[]
    def decode(self,pid,attempt):
        ok=super().decode(pid,attempt);self.events.append(dict(packet_id=pid,attempt=attempt,success=ok));return ok


class Scheduler:
    name='load drift public expectation rule';complexity='causal predictor + exact eight-opportunity fixed EDF'
    def __init__(self,observer,model,method,horizon,future=None,assignment=None,shadow=False):
        self.observer,self.model,self.method,self.horizon=observer,model,method,horizon
        self.future=future;self.assignment=assignment;self.shadow=shadow;self.rows=[];self.shadows=[]
        assert method=='oracle' or future is None
    def select(self,ctx):
        obs=self.observer.refresh(ctx);begin=perf_counter_ns();view=safety(self.model,obs,ctx,use_dominance=False)
        history=am.history_packets(self.observer.packets.values(),ctx.tick)
        legal=[a for a,ok in zip(view.actions,view.h_mask) if ok];p=None;v=None
        if self.assignment is not None:
            action=self.assignment.get(ctx.tick,'idle')
            assert action=='idle' or action in {q.packet_id for q in ctx.candidates}
        elif self.method=='EC4':action,_=ec_choice(self.model,obs,ctx)
        elif len(legal)==1:action=legal[0]
        else:
            p=problem(self.model,obs,ctx,history,self.horizon,self.method,self.future)
            v=p.calculate();action=am.choose_action(p,v,ctx)
        elapsed=perf_counter_ns()-begin
        row=dict(tick=ctx.tick,action=action,actions=view.actions,legal=view.h_mask,H=view.H,
                 observation=ec.rational(asdict(obs)),context=ec.rational(asdict(ctx)),history=history,
                 forecasts=p.forecasts if p else None,sources=p.forecast_sources if p else None,
                 vectors=ec.rational(v) if v else None,nodes=p.calls if p else 0,online_ns=elapsed,
                 end=p.end if p else None)
        self.rows.append(row)
        # Shadows run later, outside the deployable scheduler capability.
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.method)


def trial(tape,method,assignment=None,all_success=False):
    model=load_model_config(require_verified_gates=False);cc,pp=ec.public_scenario(tape)
    outcomes=tape['private_TB_outcomes'] if not all_success else {p.packet_id:[True,True] for p in pp}
    sim=ec.LeanReportedSimulator(model,cc,outcomes,horizon=tape['horizon_ticks'])
    sim.outcomes=LoggedOutcomes(outcomes)
    sim.scheduler=Scheduler(sim.observer,model,method,tape['horizon_ticks'],
        metadata(tape['packets']) if method=='oracle' else None,assignment=assignment)
    sim.add_trace(pp);start=monotonic()
    with (patch.object(ec.JointOpportunity,'calculate',side_effect=AssertionError('online teacher access')),
          patch.object(ec.OptimizedJointOpportunity,'calculate',side_effect=AssertionError('online teacher access')),
          patch.object(ec.ExactOpportunity,'calculate',side_effect=AssertionError('online teacher access'))):sim.run()
    trace=dict(method=method,actions=sim.scheduler.rows,decisions=len(sim.scheduler.rows),full_FLUSH=True,
        packet_outcomes=[dict(packet_id=q.packet_id,flow=q.flow_id,generation=q.generation_tick,
            deadline=q.deadline_tick,delivery=q.delivery_tick,on_time=q.on_time,delivered=q.delivered,
            failure_reason=q.failure_reason) for q in sim.packets.values()],
        metrics=plain(ec.metrics(sim)),actual_decodes=sim.outcomes.events,
        radio_attempts=[dict(packet_id=p.packet_id,**asdict(a)) for p in sim.packets.values() for a in p.attempts],seconds=monotonic()-start,
        nominal_probability='1/10',new_training=False,offline_future_metadata=method=='oracle')
    assert trace['decisions']==128 and sim.transitions.transitions[-1]['terminal']
    from_packets(trace['packet_outcomes'],trace['metrics'])
    return trace


def capacity(tape):
    model=load_model_config(require_verified_gates=False);_,pp=ec.public_scenario(tape)
    ops=tuple(calendar_after(model,0,tape['horizon_ticks']-1));edges={}
    for p in pp:
        edges[p.packet_id]=[k for k,o in enumerate(ops) if p.generation_tick+model.preparation_ticks<=o.start_tick
            and model.optimistic_delivery(o.end_tick)<=p.generation_tick+p.deadline_duration_ticks
            and model.pdu_bits(p.payload_bytes)<=o.budget_bits]
    match={}
    def augment(pid,seen):
        for k in edges[pid]:
            if k in seen:continue
            seen.add(k)
            if k not in match or augment(match[k],seen):match[k]=pid;return True
        return False
    for p in sorted(pp,key=lambda p:(p.generation_tick+p.deadline_duration_ticks,p.packet_id)):
        if not augment(p.packet_id,set()):return dict(passed=False,reason='no complete optimistic service matching',matched=len(match)),{}
    assert len(match)==len(pp)
    assignment={ops[k].start_tick:pid for k,pid in match.items()}
    return dict(passed=True,packets=len(pp),matched=len(match),UL_windows=len(ops),
                expected_attempts_iid01=str(F(len(pp)*11,10)),
                guarantee='all-success physical feasibility witness only; no stochastic SLA guarantee',
                matching=[dict(packet_id=pid,tx_start=ops[k].start_tick,optimistic_delivery=model.optimistic_delivery(ops[k].end_tick)) for k,pid in sorted(match.items())]),assignment
