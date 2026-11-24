"""Add receiver-report events around the unchanged G4 kernel.

Only this wrapper schedules the two additional event kinds. G4 PRIORITY and
handlers remain untouched. Physical packet results never enter the actor.
"""
from enum import Enum
import heapq
import math
from ..adapters.scheduler_adapter import ScheduledSimulator
from ..model.event_engine import Event, EventType
from ..baselines.base_scheduler import choose
from .observer import CausalObserver, PublicPacket
from .receiver import ReceiverMonitor
from .opportunity import JointOpportunity
from .contracts import load_settings
from .transitions import TransitionRecorder


class MonitorEvent(str, Enum):
    REPORT_RELEASE = 'receiver_report_release'
    MEASUREMENT = 'receiver_measurement'


class StructuredScheduler:
    name = 'forward-only structured VQ-guided RL'
    complexity = 'bounded four-opportunity probability tree plus per-candidate physical encoder'
    def __init__(self, observer, model, actor, *, greedy=False, settings=None):
        self.observer = observer; self.actor = actor; self.greedy = greedy
        self.rollout = JointOpportunity(model, settings); self.audit = []

    def select(self, context):
        obs = self.observer.refresh(context); O = self.rollout.calculate(obs, context)
        out = self.actor(obs, O, context); action = self.actor.action(out, O, greedy=self.greedy)
        logged = {k: v.detach().tolist() if hasattr(v, 'detach') else v for k, v in out.items()}
        # Masked logits use -inf internally, but evidence remains strict JSON.
        logged['logits'] = [v if math.isfinite(v) else None for v in logged['logits']]
        self.audit.append(dict(tick=context.tick, observation=obs, opportunity=O,
            action=action, actor=logged))
        candidate = next((p for p in context.candidates if p.packet_id == action), None)
        return choose(context, candidate, 'structured utility + explicit joint VQ guidance')


class ReportedSimulator(ScheduledSimulator):
    def __init__(self, model, contracts, actor, outcomes=None, *, greedy=False, settings=None):
        self.settings = settings or load_settings()
        self.observer = CausalObserver(contracts, model, self.settings)
        self.receiver = ReceiverMonitor(contracts, self.settings)
        self.transitions = TransitionRecorder(contracts)
        scheduler = StructuredScheduler(self.observer, model, actor, greedy=greedy, settings=self.settings)
        super().__init__(model, scheduler, outcomes)
        self.monitor_log = []; self.tail_accounting_tick = None
        self._schedule_monitor(self.settings['receiver_cycle_ticks'], MonitorEvent.MEASUREMENT, 70)

    def _schedule_monitor(self, time, kind, priority, **detail):
        if type(time) is not int or time < 0 or (time, priority) < self.queue.last:
            raise ValueError('invalid monitor ordering')
        event = Event(time, priority, kind.value, self.queue._sequence, kind, None, detail)
        self.queue._sequence += 1; heapq.heappush(self.queue._heap, event)

    def _handle(self, event):
        if isinstance(event.kind, MonitorEvent):
            if event.kind == MonitorEvent.REPORT_RELEASE:
                for report in event.detail['reports']:
                    self.observer.accept_released(report, event.tick)
                    self.transitions.report(self.observer.cost_ledger[-1])
                self.monitor_log.append(dict(tick=event.tick, event='report_release',
                                             watermark=event.detail['reports'][0].end))
            else:
                reports = self.receiver.measure(event.tick)
                self.monitor_log.append(dict(tick=event.tick, event='measurement', watermark=event.tick))
                self._schedule_monitor(event.tick+self.settings['receiver_delay_ticks'],
                                       MonitorEvent.REPORT_RELEASE, 35, reports=reports)
                # FLUSH all physical tail events, then exactly one final canonical measurement.
                if any(isinstance(e.kind, EventType) for e in self.queue._heap):
                    self._schedule_monitor(event.tick+self.settings['receiver_cycle_ticks'],
                                           MonitorEvent.MEASUREMENT, 70)
                else: self.tail_accounting_tick = event.tick
            return
        super()._handle(event)
        if event.kind == EventType.UL_OPPORTUNITY:
            self.transitions.action(event.tick,self.scheduler.audit[-1]['action'])
        elif event.kind == EventType.GENERATE:
            p = self.packets[event.packet_id]
            public = PublicPacket(p.packet_id, p.flow_id, p.generation_tick, p.deadline_tick,
                                  p.generation_tick+self.config.preparation_ticks, p.spec.payload_bytes,
                                  route='gateway' if p.packet_id in self._gateway_entries else 'radio')
            self.observer.register_generated(public, event.tick); self.receiver.register(public)
        elif event.kind == EventType.DELIVERED:
            self.receiver.delivered(event.packet_id, event.tick)
            if event.packet_id in self._gateway_entries:
                self.transitions.exogenous_delivery(event.packet_id,event.tick,self.packets[event.packet_id].deadline_tick)
            else:self.transitions.delivery(event.packet_id,event.tick,self.packets[event.packet_id].deadline_tick)
        elif event.kind == EventType.DEADLINE_CHECK:
            self.receiver.deadline(event.packet_id, event.tick)

    def run(self, until_tick=None):
        if until_tick is not None:
            raise ValueError('3C episode contract requires complete FLUSH, not partial truncation')
        result=super().run()
        self.transitions.finish(self.now)
        return result
