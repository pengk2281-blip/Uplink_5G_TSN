"""Public-only estimation and private time-indexed outcome injection.

All G4 event handlers and receiver/debt settlement are inherited unchanged.
No scheduler has a simulator, regime schedule, uniform tape or future packets.
"""
from collections import deque
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from time import perf_counter_ns
from ..stage8c4h.runtime import LeanReportedSimulator, rule_action, guidance
from ..stage8c4j.runtime import metrics
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...baselines.base_scheduler import choose
from ...model.event_engine import EventType
from .grid import probability

class ReleasedEstimator:
    def __init__(self):
        self.cursor=0; self.window=deque(maxlen=64); self.ewma=F(1,10); self.total=0
    def update(self,ctx):
        if len(ctx.feedback_history)<self.cursor: raise ValueError('released history regressed')
        for x in ctx.feedback_history[self.cursor:]:
            if x.tick>ctx.tick: raise ValueError('future feedback')
            miss=int(not x.success); self.window.append(miss)
            self.ewma=((15*self.ewma+miss)/16).limit_denominator(1000)
            self.total+=1
        self.cursor=len(ctx.feedback_history)
    @property
    def sliding(self): return F(1+sum(self.window),10+len(self.window))

class AdaptiveScheduler:
    name='4M frozen structure/public statistical estimator'
    complexity='frozen four-opportunity exact O'
    def __init__(self,observer,model,kind):
        if kind not in ('C0','C1','C2W','C2E','H'): raise ValueError(kind)
        self.observer=observer; self.model=model; self.kind=kind
        self.estimator=ReleasedEstimator(); self.current_probability=None
        self.rollouts={}; self.audit=[]; self.last=None
    def select(self,ctx):
        obs=self.observer.refresh(ctx); self.estimator.update(ctx)
        p=(self.current_probability if self.kind=='C1' else self.estimator.sliding if self.kind=='C2W'
           else self.estimator.ewma if self.kind=='C2E' else F(1,10))
        if p is None: raise ValueError('current-regime oracle input absent')
        # Belief copy only. Physical model, H and opportunity definition unchanged.
        if p not in self.rollouts:
            self.rollouts[p]=OptimizedJointOpportunity(replace(self.model,tb_failure_probability=p))
        O=self.rollouts[p].calculate(obs,ctx)
        action=rule_action('B1' if self.kind=='H' else 'B4',obs,O,ctx)
        g=guidance(obs,O); gz=guidance(obs,O,Y=False); gy=guidance(obs,O,Z=False)
        legal=[j for j,ok in enumerate(O.legal_mask) if ok]
        def action_for(values):
            pp={v.packet_id:v for v in ctx.candidates}
            return min((O.action_ids[j] for j in legal),key=lambda a:(-values[O.action_ids.index(a)],
                       pp[a].deadline_tick if a in pp else 10**30,a))
        self.last=(obs,O,ctx)
        self.audit.append(dict(tick=ctx.tick,action=action,p_hat=p,p_window=self.estimator.sliding,
            p_ewma=self.estimator.ewma,released_feedback=self.estimator.total,legal=len(legal),
            O_ns=O.elapsed_ns,branches=O.branches,nodes=O.nodes,
            actions=O.action_ids,mask=O.legal_mask,g=g,gz=gz,gy=gy,
            Y_changes_ranking=action_for(gz)!=action_for(g),Z_changes_ranking=action_for(gy)!=action_for(g),
            Z=[v.Z for v in obs.flows],Y=[v.Y for v in obs.flows],
            N=[v.N for v in obs.flows],M=[v.M for v in obs.flows],U=[v.U for v in obs.flows],
            flow_ids=O.flow_ids,H=O.H))
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),self.name)

def uniform(sid,replica,pid,attempt):
    return int.from_bytes(sha256(f'4M-crn-v1|{sid}|{replica}|{pid}|{attempt}'.encode()).digest()[:8],'big')

class Executor(LeanReportedSimulator):
    def __init__(self,model,contracts,scenario,replica,kind):
        # Dummy future booleans stay private and are locked at actual TX_START.
        dummy={p['packet_id']:(True,True) for p in scenario['packets']}
        super().__init__(model,contracts,dummy,horizon=scenario['horizon_ticks'])
        self.scheduler=AdaptiveScheduler(self.observer,model,kind)
        self.scenario_id=scenario['id']; self._regimes=scenario['regimes']
        self._replica=replica; self.locked=[]; self.private_probability_audit=[]
    def _handle(self,event):
        if event.kind==EventType.UL_OPPORTUNITY:
            p=probability(self._regimes,event.tick)
            if self.scheduler.kind=='C1': self.scheduler.current_probability=p
            super()._handle(event)
            self.private_probability_audit.append(p)
            return
        if event.kind==EventType.TX_START:
            attempt=self.packets[event.packet_id].attempt_count+1
            p=probability(self._regimes,event.tick)
            u=uniform(self.scenario_id,self._replica,event.packet_id,attempt)
            success=u*p.denominator>=p.numerator*2**64
            seq=list(self.outcomes._outcomes[event.packet_id]); seq[attempt-1]=success
            self.outcomes._outcomes[event.packet_id]=tuple(seq)
            self.locked.append(dict(packet=event.packet_id,attempt=attempt,tick=event.tick,p=p,uniform=u,success=success))
        super()._handle(event)

def run(scenario,replica,kind):
    from ..stage8c4.common import public_scenario
    from ...model.config import load_model_config
    cc,pp=public_scenario(scenario);model=load_model_config(require_verified_gates=False)
    sim=Executor(model,cc,scenario,replica,kind);sim.add_trace(pp)
    start=perf_counter_ns();sim.run();ns=perf_counter_ns()-start
    # Truth joins are offline only: scheduler audit itself contains no hidden p.
    assert len(sim.scheduler.audit)==len(sim.private_probability_audit)
    audit=[dict(r,p_true=p) for r,p in zip(sim.scheduler.audit,sim.private_probability_audit)]
    packets=[dict(flow=p.flow_id,deadline=p.deadline_tick,on_time=p.on_time) for p in sim.packets.values()]
    from ..stage8c4h.replay import unavailable_segments
    segments={i:unavailable_segments(sim,i,sim.tail_accounting_tick) for i,c in sim.observer.contracts.items() if c.has_time}
    return dict(scenario=scenario['id'],controller=kind,CRN=replica,metrics=metrics(sim),audit=audit,
        packet_outcomes=packets,unavailable_segments=segments,locked=sim.locked,
        trace_sha=sha256(str(pp).encode()).hexdigest(),
        uniform_sha=sha256(str([(p.packet_id,a,uniform(sim.scenario_id,replica,p.packet_id,a)) for p in pp for a in (1,2)]).encode()).hexdigest(),
        elapsed_ns=ns,O_ns=sum(r['O_ns'] for r in audit),policy_updates=0,certification_access=False)
