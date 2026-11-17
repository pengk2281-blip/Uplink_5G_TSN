"""Expose a causal UL decision view, then delegate execution to the G4 kernel.

The temporary packet mapping limits ONLY the inherited admission handler's
candidate iteration. It does not copy packets or implement any event physics.
Success/failure is visible to the policy only upon UE feedback, never at decode.
No actual CQF queue, future generation/outcome, or delivery state is exported.
"""
from dataclasses import asdict
from fractions import Fraction
from time import perf_counter_ns
from ..baselines.base_scheduler import Candidate, Context, Decision, FeedbackObservation
from ..model.event_engine import Simulator, EventType
from ..model.resources import ResourceBook
from ..model.traffic import State


class ScheduledSimulator(Simulator):
    def __init__(self, config, scheduler, outcomes=None):
        super().__init__(config, outcomes)
        self.scheduler = scheduler
        self.decisions = []
        self._local = {}
        self._feedback = []
        self._served = []

    def _context(self, event):
        op, tick = event.detail['opportunity'], event.tick
        ready = sorted((p for p in self.packets.values() if p.current_state == State.READY
                        and p.packet_id not in self._admission_pending), key=lambda p: p.packet_id)
        legal, rejected = [], []
        for p in ready:
            if p.ready_tick > tick:
                raise RuntimeError('future readiness in UL observation')
            reason = None
            if self.config.optimistic_delivery(op.end_tick) > p.deadline_tick:
                reason = 'no_on_time_opportunity'
            else:
                trial = ResourceBook()
                trial.reservations = list(self.resources.reservations)
                reason = trial.admit(op, p.packet_id, p.spec.ue_id, self.config.pdu_bits(p.spec.payload_bytes))
            if reason:
                rejected.append((p.packet_id, reason))
            else:
                legal.append(Candidate(p.packet_id, p.flow_id, p.spec.ue_id, p.generation_tick,
                    p.deadline_tick, p.ready_tick, p.attempt_count, self.config.pdu_bits(p.spec.payload_bytes)))
        local_count = sum(not item['reported_terminal'] and tick <= item['deadline_tick']
                          for item in self._local.values())
        return Context(tick, op.opportunity_id, op.end_tick, tuple(op.rb_indices), op.budget_bits,
                       tuple(legal), tuple(self._feedback), local_count, tuple(self._served)), rejected

    @staticmethod
    def _validate(context, decision):
        if not isinstance(decision, Decision):
            raise ValueError('scheduler must return Decision')
        if type(decision.packet_ids) is not tuple or len(decision.packet_ids) > 1:
            raise ValueError('whole-TB interface permits at most one packet')
        if decision.opportunity_id != context.opportunity_id or decision.rb_indices != context.rb_indices:
            raise ValueError('allocation must name the current full resource opportunity')
        if any(pid not in {p.packet_id for p in context.candidates} for pid in decision.packet_ids):
            raise ValueError('selected packet is not an eligible current candidate')
        if (type(decision.metadata) is not tuple or any(type(v) is not tuple or len(v) != 2
                or any(type(x) is not str for x in v) for v in decision.metadata)):
            raise ValueError('metadata must be immutable string pairs')

    def _handle(self, event):
        if event.kind == EventType.UL_OPPORTUNITY:
            context, rejected = self._context(event)
            begin = perf_counter_ns()
            decision = self.scheduler.select(context)
            elapsed = perf_counter_ns() - begin
            self._validate(context, decision)  # atomic rejection before reservation/state mutation
            self.decisions.append({'tick': event.tick, 'context': asdict(context),
                                   'decision': asdict(decision), 'cpu_ns': elapsed})
            for pid, reason in rejected:
                self.queue.schedule(event.tick, EventType.RESOURCE_REJECTED, pid,
                                    reason=reason, opportunity_id=context.opportunity_id)
            original = self.packets
            self.packets = {pid: original[pid] for pid in decision.packet_ids}
            try:
                super()._handle(event)
            finally:
                self.packets = original
            self._served.extend((pid, event.tick, context.opportunity_id) for pid in decision.packet_ids)
            return
        super()._handle(event)
        if event.kind == EventType.GENERATE and event.packet_id not in self._gateway_entries:
            p = self.packets[event.packet_id]
            self._local[p.packet_id] = {'deadline_tick': p.deadline_tick, 'reported_terminal': False}
        elif event.kind == EventType.FEEDBACK and event.packet_id in self._local:
            d = event.detail
            self._feedback.append(FeedbackObservation(event.packet_id, event.tick, d['attempt'], d['success']))
            if d['success'] or d['attempt'] >= self.config.max_attempts:
                self._local[event.packet_id]['reported_terminal'] = True

    def report(self):
        result = super().export()
        delays = list(result['metrics']['delivery_delays_ticks'].values())
        def rational(values):
            if not values:
                return None
            value = Fraction(sum(values), len(values))
            return {'numerator': value.numerator, 'denominator': value.denominator}
        result.update(admission_policy=self.scheduler.name, scheduler=self.scheduler.name,
                      decisions=self.decisions)
        result['metrics'].update(
            retransmission_count=sum(max(p.attempt_count - 1, 0) for p in self.packets.values()),
            cqf_overflow=sum(p.failure_reason in ('cqf_buffer_overflow', 'cqf_gate_capacity_exceeded')
                             for p in self.packets.values()),
            mean_delivery_delay_ticks=rational(delays), maximum_delivery_delay_ticks=max(delays, default=None))
        result['decision_cost'] = {
            'calls': len(self.decisions), 'complexity': self.scheduler.complexity,
            'mean_candidates': rational([len(d['context']['candidates']) for d in self.decisions]),
            'mean_cpu_ns': rational([d['cpu_ns'] for d in self.decisions]),
            'max_local_queue_at_UL': max((d['context']['local_queue_packets'] for d in self.decisions), default=0),
            'mean_local_queue_at_UL': rational([d['context']['local_queue_packets'] for d in self.decisions]),
            'sampling_scope': 'UL decision instants only; CPU time is diagnostic, excluded from event ticks'}
        return result
