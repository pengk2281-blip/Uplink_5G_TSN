"""Lossless public-history projection and lean rule executor; no learning.

Only the executor owns future arrivals/outcomes. Rules receive immutable public
DTOs. G4 handlers, receiver reports and business-debt recursion are inherited.
"""
from dataclasses import replace
from fractions import Fraction as F
from time import perf_counter_ns
import copy
import gzip
import pickle

from ...structured_rl.observer import CausalObserver, FlowView, Observation
from ...structured_rl.adapter import ReportedSimulator, MonitorEvent
from ...structured_rl.receiver import ReceiverMonitor
from ...structured_rl.transitions import TransitionRecorder
from ...structured_rl.contracts import load_settings
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...adapters.scheduler_adapter import ScheduledSimulator
from ...baselines.base_scheduler import choose
from ...model.event_engine import Simulator, EventType
from ..stage8c4g.exact import calendar_after
from .common import OUT


class IncrementalObserver(CausalObserver):
    """Caches only immutable public TX/ACK histories, never executor state."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tx = {}; self._ack = {}; self._q = {}
        self._tx_cursor = self._ack_cursor = 0
        self._delivery_cache = {}

    def delivery_from_TX(self, stamp):
        if stamp not in self._delivery_cache:
            op = next(calendar_after(self.model, stamp, stamp))
            self._delivery_cache[stamp] = self.model.optimistic_delivery(op.end_tick)
        return self._delivery_cache[stamp]

    def refresh(self, context):
        now = context.tick; dirty = set(self.packets).difference(self._q)
        if len(context.service_history) < self._tx_cursor or len(context.feedback_history) < self._ack_cursor:
            raise ValueError('public history regressed')
        for pid, stamp, _ in context.service_history[self._tx_cursor:]:
            if stamp > now or pid not in self.packets: raise ValueError('future/unknown service')
            self._tx.setdefault(pid, []).append(stamp); dirty.add(pid)
        for x in context.feedback_history[self._ack_cursor:]:
            if x.tick > now or x.packet_id not in self.packets: raise ValueError('unreleased feedback')
            self._ack[x.packet_id] = x; dirty.add(x.packet_id)
        self._tx_cursor = len(context.service_history); self._ack_cursor = len(context.feedback_history)
        current = {p.packet_id: p for p in context.candidates}; dirty.update(current)
        for pid in dirty:
            p = self.packets[pid]; a = len(self._tx.get(pid, ())); x = self._ack.get(pid)
            pending = a > (x.attempt if x else 0); good = bool(x and x.success)
            ready = x.tick + self.model.preparation_ticks if x and not x.success else p.ready
            if pid in current:
                if current[pid].attempt_count != a: raise ValueError('attempt histories disagree')
                ready = current[pid].ready_tick
            d = self.delivery_from_TX(self._tx[pid][-1]) if good else None
            self._q[pid] = replace(p, attempts=a, ready=ready, acknowledged=good,
                                   feedback_pending=pending, predicted_delivery=d)
        uncertain = {i: False for i in self.contracts}
        for pid, p in self._q.items():
            i = p.flow_id; wm = self._flows[i]['watermark']
            if ((wm < p.deadline <= now and pid not in self._settled) or
                (p.route == 'gateway' and pid not in self._settled) or
                (p.predicted_delivery is not None and wm < p.predicted_delivery <= now)):
                uncertain[i] = True
            if p.feedback_pending and pid in self._tx:
                d = self.delivery_from_TX(self._tx[pid][-1])
                uncertain[i] |= wm < d <= now and d <= p.deadline
        views = []
        for i, c in sorted(self.contracts.items()):
            f = self._flows[i]; wm = f['watermark']
            pending = max(0, now//self.settings['receiver_cycle_ticks']-wm//self.settings['receiver_cycle_ticks'])
            views.append(FlowView(c, f['Z'], f['Y'], wm, f['first'], f['last'], pending,
                                  not uncertain[i], f['N'], f['M'], f['U'], f['ewma']))
        return Observation(now, tuple(views), tuple(self._q[k] for k in sorted(self._q)
            if self._q[k].deadline >= now), tuple(current), self.model.cqf_phase_ticks, context.local_queue_packets)


def guidance(obs, O, *, Z=True, Y=True):
    out = []
    for dx, du in zip(O.delta_X, O.delta_U):
        out.append(sum((v.Z*x if Z else F(0)) -
            (v.Y*u/v.contract.period**2 if Y and v.Y is not None else F(0))
            for v, x, u in zip(obs.flows, dx, du)))
    return tuple(out)


def rule_action(kind, obs, O, context):
    pp = {p.packet_id: p for p in context.candidates}
    legal = tuple(a for a, ok in zip(O.action_ids, O.legal_mask) if ok)
    choices = tuple(pp) if kind == 'B0' else legal
    if not choices: return 'idle'
    flows = {v.contract.flow_id: v for v in obs.flows}
    g = dict(zip(O.action_ids, guidance(obs, O)))
    def priority(a):
        if a == 'idle': return (F(0), 10**30, a)
        p = pp[a]; v = flows[p.flow_id]
        weight = (v.Z if kind == 'B2' else v.Z+(v.Y/v.contract.period if v.Y is not None else 0)
                  if kind == 'B3' else g[a] if kind == 'B4' else 0)
        return (-weight, p.deadline_tick, a)
    return min(choices, key=priority)


class RuleScheduler:
    name = '4H deterministic public rule'
    complexity = 'frozen exact four-opportunity O'
    def __init__(self, observer, model, kind='B4', *, mirror=False):
        self.observer = observer; self.rollout = OptimizedJointOpportunity(model)
        self.kind = kind; self.audit = []; self.last = None
        self.mirror = CausalObserver(tuple(observer.contracts.values()), model) if mirror else None
        self.mirror_checks = 0

    def select(self, context):
        obs = self.observer.refresh(context)
        if self.mirror is not None:
            # Registration/reports are copied at their public release times only.
            for pid, p in self.observer.packets.items():
                if pid not in self.mirror.packets: self.mirror.register_generated(p, context.tick)
            for r in self.observer.report_log[len(self.mirror.report_log):]:
                self.mirror.accept_released(r, context.tick)
            assert self.mirror.refresh(context) == obs, 'public DTO projection mismatch'
            self.mirror_checks += 1
        O = self.rollout.calculate(obs, context); action = rule_action(self.kind, obs, O, context)
        self.last = (obs, O, context)
        g = guidance(obs, O); legal = [j for j, ok in enumerate(O.legal_mask) if ok]
        values = sorted((g[j] for j in legal), reverse=True)
        gap = values[0]-values[1] if len(values)>1 else None
        b3 = rule_action('B3', obs, O, context); b4 = rule_action('B4', obs, O, context)
        gz, gy = guidance(obs, O, Y=False), guidance(obs, O, Z=False)
        def chosen(v):
            best=max(v[j] for j in legal)
            cc=[O.action_ids[j] for j in legal if v[j]==best]
            return min(cc,key=lambda a:(next((p.deadline_tick for p in context.candidates if p.packet_id==a),10**30),a))
        ext = False
        for j in legal:
            pid=O.action_ids[j]
            if pid=='idle': continue
            fid=next(p.flow_id for p in context.candidates if p.packet_id==pid)
            ext |= any(i!=fid and (x!=0 or u!=0) for i,x,u in zip(O.flow_ids,O.delta_X[j],O.delta_U[j]))
        row = dict(tick=context.tick,action=action,candidates=len(context.candidates),legal=len(legal),
            gap=gap,reasonable=sum(values[0]-g[j]<=F(1,20) for j in legal),
            O_ns=O.elapsed_ns,nodes=O.nodes,branches=O.branches,depth=O.depth,
            b3=b3,b4=b4,O_change=b3!=b4,Z_tag=chosen(gy)!=b4,Y_tag=chosen(gz)!=b4,
            cross_flow_externality=ext,H_critical=any(n>sk for n,sk in O.H[:-1]),
            Y_positive=any(v.Y is not None and v.Y>0 for v in obs.flows),
            Y_action_sensitive=any(max(O.U[j][i] for j in legal)>min(O.U[j][i] for j in legal)
                for i,v in enumerate(obs.flows) if v.Y is not None and O.time_masks[i]),
            Y_safe=any(O.time_masks), Z=[v.Z for v in obs.flows],Y=[v.Y for v in obs.flows],
            N=[v.N for v in obs.flows],M=[v.M for v in obs.flows],U=[v.U for v in obs.flows],
            guidance=g,actions=O.action_ids,mask=O.legal_mask)
        self.audit.append(row)
        return choose(context, next((p for p in context.candidates if p.packet_id==action),None), self.kind)


class LeanReportedSimulator(ReportedSimulator):
    """Same wrapper/core execution; compact decision logs and full-H monitoring."""
    def __init__(self, model, contracts, outcomes, kind='B4', *, horizon=None, mirror=False, roots=None):
        self.settings=load_settings(); self.horizon=horizon
        self.observer=IncrementalObserver(contracts,model,self.settings)
        self.receiver=ReceiverMonitor(contracts,self.settings); self.transitions=TransitionRecorder(contracts)
        scheduler=RuleScheduler(self.observer,model,kind,mirror=mirror)
        ScheduledSimulator.__init__(self,model,scheduler,outcomes)
        self.monitor_log=[]; self.tail_accounting_tick=None
        self._schedule_monitor(self.settings['receiver_cycle_ticks'],MonitorEvent.MEASUREMENT,70)
        self.root_targets=list(roots or ()); self.captured=[]; self.scenario_id=''

    def apply_UL(self,event,context,rejected,decision):
        self._validate(context,decision)
        self.decisions.append(dict(tick=event.tick,packet_ids=decision.packet_ids,
            feedback_count=len(context.feedback_history),service_count=len(context.service_history)))
        for pid, reason in rejected:
            self.queue.schedule(event.tick,EventType.RESOURCE_REJECTED,pid,reason=reason,opportunity_id=context.opportunity_id)
        original=self.packets; self.packets={pid:original[pid] for pid in decision.packet_ids}
        try: Simulator._handle(self,event)
        finally: self.packets=original
        self._served.extend((pid,event.tick,context.opportunity_id) for pid in decision.packet_ids)
        self.transitions.action(event.tick,decision.packet_ids[0] if decision.packet_ids else 'idle')

    def _handle(self,event):
        if event.kind==EventType.UL_OPPORTUNITY:
            context,rejected=self._context(event); decision=self.scheduler.select(context)
            if self.root_targets:
                target,end=self.root_targets[0]
                if event.tick>=end: self.root_targets.pop(0)
                elif event.tick>=target and sum(self.scheduler.last[1].legal_mask)>1:
                    self.capture(event,context,rejected,decision,target); self.root_targets.pop(0)
            self.apply_UL(event,context,rejected,decision)
            return
        super()._handle(event)
        if (event.kind==MonitorEvent.MEASUREMENT and self.tail_accounting_tick is not None
                and self.horizon is not None and self.tail_accounting_tick<self.horizon):
            self.tail_accounting_tick=None
            self._schedule_monitor(event.tick+self.settings['receiver_cycle_ticks'],MonitorEvent.MEASUREMENT,70)

    def run(self,until_tick=None):
        if until_tick is not None: raise ValueError('complete FLUSH only')
        if not self._started and self.horizon is not None:
            last=max(self.horizon,max((p.generation_tick+p.deadline_duration_ticks for p in self._specs.values()),default=0))
            for op in self.config.opportunities(last):
                self.queue.schedule(op.start_tick,EventType.UL_OPPORTUNITY,opportunity_id=op.opportunity_id,opportunity=op)
            self._started=True
        return super().run()

    def capture(self,event,context,rejected,decision,target):
        # Private simulation forks are offline diagnostic executors, not actors.
        attributes=[(self,'log'),(self,'decisions'),(self,'monitor_log'),(self,'captured'),
            (self.scheduler,'audit'),(self.observer,'cost_ledger'),(self.observer,'report_log'),
            (self.transitions,'transitions'),(self.transitions,'prelude')]
        saved=[(obj,key,getattr(obj,key)) for obj,key in attributes]
        try:
            for obj,key,_ in saved:setattr(obj,key,[])
            twin=copy.deepcopy(self);twin.root_targets=[];twin.scheduler.mirror=None
        finally:
            for obj,key,value in saved:setattr(obj,key,value)
        name=f'{self.scenario_id.replace("/","__")}_{target}.pkl.gz';path=OUT/'private_roots'/name;path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wb') as f:pickle.dump((twin,event,context,rejected,self.scheduler.last,decision),f)
        self.captured.append(name)


def metrics(sim):
    rows=[]; horizon=sim.tail_accounting_tick
    for i,c in sorted(sim.observer.contracts.items()):
        f=sim.observer._flows[i]; miss=F(f['M'],f['N']) if f['N'] else F(0)
        tr=F(f['U'],horizon) if c.has_time else None
        rows.append(dict(flow=i,traffic_class=c.traffic_class,N=f['N'],M=f['M'],miss_rate=miss,
            epsilon=c.epsilon,avg_margin=c.epsilon-miss,U_ticks=f['U'],time_ratio=tr,
            time_margin=c.eta_time-tr if tr is not None else None,Z=f['Z'],Y=f['Y'],
            satisfied=miss<=c.epsilon and (tr is None or tr<=c.eta_time)))
    n=len(sim.packets); good=sum(p.on_time for p in sim.packets.values())
    return dict(generated=n,on_time=good,on_time_ratio=F(good,n),misses=n-good,
        worst_flow_miss=max(v['miss_rate'] for v in rows),
        average_excess=sum(max(F(0),-v['avg_margin']) for v in rows)/len(rows),
        time_excess=sum(max(F(0),-v['time_margin']) for v in rows if v['time_margin'] is not None)/sum(v['traffic_class']=='A' for v in rows),
        satisfied_ratio=F(sum(v['satisfied'] for v in rows),len(rows)),
        undelivered=sum(not p.delivered for p in sim.packets.values()),late=sum(p.delivered and not p.on_time for p in sim.packets.values()),
        attempts=sum(p.attempt_count for p in sim.packets.values()),retries=sum(max(0,p.attempt_count-1) for p in sim.packets.values()),
        cqf_overflow=sum(p.failure_reason in ('cqf_buffer_overflow','cqf_gate_capacity_exceeded') for p in sim.packets.values()),
        flows=rows,accounting_tick=horizon,final_release_tick=sim.now,
        decisions=len(sim.decisions),physical_event_count=len(sim.log))
