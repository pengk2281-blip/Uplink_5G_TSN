"""Minimal deterministic event kernel. Ordering is (tick, priority, key, seq).

No post-generation time conversion and no future outcomes enter admission.
Deadline miss is an orthogonal flag: in-flight late delivery is still recorded.
"""
from dataclasses import asdict, dataclass, field
from enum import Enum
import heapq
from .cqf_service import CQFService
from .radio_service import DeterministicOutcomes
from .resources import ResourceBook
from .traffic import Attempt, Packet, PacketSpec, State
from .timebase import integer_tick
from ..evaluation.metrics import meets_deadline, summarize


class EventType(str, Enum):
    TX_COMPLETE = 'transmission_complete'
    DECODE_COMPLETE = 'decode_complete'
    SUCCESS = 'transmission_success'
    FAILURE = 'transmission_failure'
    FORWARD_COMPLETE = 'forwarding_complete'
    CQF_COMPLETE = 'cqf_service_complete'
    DELIVERED = 'packet_delivered'
    GENERATE = 'packet_generation'
    PREP_START = 'ue_preparation_start'
    FEEDBACK = 'feedback_ready'
    RETRY_PREP = 'retransmission_preparation'
    PREP_COMPLETE = 'ue_preparation_complete'
    CQF_GATE = 'cqf_gate_service'
    CQF_START = 'cqf_service_start'
    CQF_ENQUEUE = 'cqf_enqueue'
    UL_OPPORTUNITY = 'ul_opportunity'
    RESOURCE_REJECTED = 'resource_rejected'
    TX_START = 'transmission_start'
    DEADLINE_CHECK = 'deadline_check'
    DEADLINE_MISS = 'deadline_miss'
    UNDELIVERED = 'undelivered'


PRIORITY = {
    EventType.TX_COMPLETE: 10, EventType.DECODE_COMPLETE: 11,
    EventType.SUCCESS: 12, EventType.FAILURE: 12,
    EventType.FORWARD_COMPLETE: 13, EventType.CQF_COMPLETE: 14,
    EventType.DELIVERED: 15, EventType.GENERATE: 20,
    EventType.PREP_START: 21, EventType.FEEDBACK: 22,
    EventType.RETRY_PREP: 23, EventType.PREP_COMPLETE: 24,
    EventType.CQF_GATE: 30, EventType.CQF_START: 31, EventType.CQF_ENQUEUE: 32,
    EventType.UL_OPPORTUNITY: 40, EventType.RESOURCE_REJECTED: 41,
    EventType.TX_START: 42, EventType.DEADLINE_CHECK: 50,
    EventType.DEADLINE_MISS: 51, EventType.UNDELIVERED: 52,
}


@dataclass(order=True, frozen=True)
class Event:
    tick: int
    priority: int
    stable_key: str
    sequence: int
    kind: EventType = field(compare=False)
    packet_id: str | None = field(compare=False, default=None)
    detail: dict = field(compare=False, default_factory=dict)


class EventQueue:
    def __init__(self):
        self._heap = []
        self._sequence = 0
        self.last = (-1, -1)

    def schedule(self, tick, kind, packet_id=None, **detail):
        integer_tick(tick)
        kind = EventType(kind)
        priority = PRIORITY[kind]
        if (tick, priority) < self.last:
            raise ValueError('cannot schedule into the past or an earlier same-tick phase')
        key = packet_id if packet_id is not None else str(detail.get('opportunity_id', detail.get('boundary_tick', '')))
        event = Event(tick, priority, key, self._sequence, kind, packet_id, detail)
        self._sequence += 1
        heapq.heappush(self._heap, event)
        return event

    def pop(self):
        event = heapq.heappop(self._heap)
        if (event.tick, event.priority) < self.last:
            raise RuntimeError('event order regressed')
        self.last = (event.tick, event.priority)
        return event

    @property
    def next_tick(self):
        return self._heap[0].tick if self._heap else None

    def __bool__(self):
        return bool(self._heap)


class Simulator:
    def __init__(self, config, outcomes=None):
        self.config = config
        self.queue = EventQueue()
        self.outcomes = DeterministicOutcomes(outcomes or {})
        self.resources = ResourceBook()
        self.cqf = CQFService(config)
        self.packets = {}
        self.log = []
        self._specs = {}
        self._gateway_entries = {}
        self._gates = set()
        self._admission_pending = set()
        self._started = False
        self.now = 0

    def add_trace(self, specs):
        self._add(specs, {})

    def add_gateway_trace(self, specs, entry_ticks):
        """Explicit CQF-only counterexample inputs; never pretend they traversed radio."""
        specs = tuple(specs)
        if set(entry_ticks) != {s.packet_id for s in specs}:
            raise ValueError('gateway trace needs exactly one entry per packet')
        self._add(specs, entry_ticks)

    def _add(self, specs, entries):
        if self._started:
            raise ValueError('trace is immutable once simulation starts')
        specs = tuple(specs)
        ids = [s.packet_id for s in specs]
        if len(ids) != len(set(ids)) or set(ids).intersection(self._specs):
            raise ValueError('packet_id must be unique across the whole trace')
        for spec in specs:
            if not isinstance(spec, PacketSpec) or spec.cell_id != 'cell0':
                raise ValueError('first kernel supports one cell')
            if spec.packet_id in entries:
                integer_tick(entries[spec.packet_id])
                if entries[spec.packet_id] < spec.generation_tick:
                    raise ValueError('gateway entry precedes generation')
            elif not self.outcomes.contains(spec.packet_id):
                raise ValueError('explicit deterministic outcomes required')
        for spec in specs:
            self._specs[spec.packet_id] = spec
            self.queue.schedule(spec.generation_tick, EventType.GENERATE, spec.packet_id)
            self.queue.schedule(spec.generation_tick + spec.deadline_duration_ticks, EventType.DEADLINE_CHECK, spec.packet_id)
        self._gateway_entries.update(entries)

    def run(self, until_tick=None):
        if until_tick is not None:
            integer_tick(until_tick)
            if until_tick < self.now:
                raise ValueError('cannot move observation horizon backwards')
        if not self._started:
            last = max((s.generation_tick + s.deadline_duration_ticks for s in self._specs.values()), default=0)
            if any(p not in self._gateway_entries for p in self._specs):
                for op in self.config.opportunities(last):
                    self.queue.schedule(op.start_tick, EventType.UL_OPPORTUNITY, opportunity_id=op.opportunity_id, opportunity=op)
            self._started = True
        while self.queue and (until_tick is None or self.queue.next_tick <= until_tick):
            event = self.queue.pop()
            if event.tick < self.now:
                raise ValueError('event precedes the already observed simulation horizon')
            self.now = event.tick
            self._handle(event)
        if until_tick is not None:
            self.now = max(self.now, until_tick)
        return self.metrics()

    def metrics(self):
        return summarize(self.packets.values(), finalized=not self.queue, elapsed_ticks=self.now,
                         reservations=self.resources.reservations, ticks_per_ms=self.config.ticks_per_ms)

    def _handle(self, event):
        p = self.packets.get(event.packet_id)
        before = p.current_state.value if p else None
        detail = dict(event.detail)
        # Runtime objects are private; log only portable primitives/identifiers.
        if 'opportunity' in detail:
            detail['opportunity'] = asdict(detail['opportunity'])
        kind, tick, pid = event.kind, event.tick, event.packet_id
        if kind == EventType.GENERATE:
            if p is not None:
                raise ValueError('duplicate packet generation')
            p = Packet(self._specs[pid])
            self.packets[pid] = p
            if pid in self._gateway_entries:
                p.transition(State.GATEWAY_TRANSIT, tick)
                detail['scope'] = 'CQF_only_explicit_gateway_trace'
                entry = self._gateway_entries[pid]
                self.queue.schedule(entry, EventType.CQF_ENQUEUE if entry == tick else EventType.FORWARD_COMPLETE, pid)
            else:
                self.queue.schedule(tick, EventType.PREP_START, pid)
        elif kind == EventType.PREP_START:
            p.transition(State.PREPARING, tick)
            self.queue.schedule(tick + self.config.preparation_ticks, EventType.PREP_COMPLETE, pid)
        elif kind == EventType.PREP_COMPLETE:
            if p.current_state in (State.PREPARING, State.RETRY_PREPARING):
                p.ready_tick = tick
                p.transition(State.READY, tick)
            else:
                detail['ignored'] = 'already_terminal'
        elif kind == EventType.UL_OPPORTUNITY:
            op = event.detail['opportunity']
            ready = sorted((x for x in self.packets.values() if x.current_state == State.READY
                            and x.packet_id not in self._admission_pending),
                           key=lambda x: (x.generation_tick, x.packet_id))
            for candidate in ready:
                if candidate.ready_tick > tick:
                    raise RuntimeError('ready packet has future readiness')
                if self.config.optimistic_delivery(op.end_tick) > candidate.deadline_tick:
                    self.queue.schedule(tick, EventType.RESOURCE_REJECTED, candidate.packet_id,
                                        reason='no_on_time_opportunity', opportunity_id=op.opportunity_id)
                    continue
                reason = self.resources.admit(op, candidate.packet_id, candidate.spec.ue_id,
                                              self.config.pdu_bits(candidate.spec.payload_bytes))
                if reason:
                    self.queue.schedule(tick, EventType.RESOURCE_REJECTED, candidate.packet_id,
                                        reason=reason, opportunity_id=op.opportunity_id)
                else:
                    # Prevent a second same-tick opportunity from selecting this UE/packet.
                    self._admission_pending.add(candidate.packet_id)
                    self.queue.schedule(tick, EventType.TX_START, candidate.packet_id, end_tick=op.end_tick,
                                        opportunity_id=op.opportunity_id, attempt=candidate.attempt_count + 1)
        elif kind == EventType.RESOURCE_REJECTED:
            if event.detail['reason'] != 'no_on_time_opportunity' or p.last_rejection is None:
                p.last_rejection = event.detail['reason']
        elif kind == EventType.TX_START:
            self._admission_pending.remove(pid)
            p.attempts.append(Attempt(p.attempt_count + 1, event.detail['opportunity_id'], tick))
            p.transition(State.TRANSMITTING, tick)
            if p.attempt_count > self.config.max_attempts:
                raise RuntimeError('retry limit exceeded')
            if p.first_tx_tick is None:
                p.first_tx_tick = tick
            else:
                p.retransmission_tick = tick
            self.queue.schedule(event.detail['end_tick'], EventType.TX_COMPLETE, pid, attempt=p.attempt_count)
        elif kind == EventType.TX_COMPLETE:
            p.attempts[-1].tx_end_tick = tick
            p.transition(State.DECODING, tick)
            self.queue.schedule(tick + self.config.decode_ticks, EventType.DECODE_COMPLETE, pid, attempt=p.attempt_count)
        elif kind == EventType.DECODE_COMPLETE:
            a = p.attempts[-1]
            a.decode_tick = p.decode_tick = tick
            a.success = self.outcomes.decode(pid, a.number)
            self.queue.schedule(tick, EventType.SUCCESS if a.success else EventType.FAILURE, pid, attempt=a.number)
        elif kind in (EventType.SUCCESS, EventType.FAILURE):
            success = kind == EventType.SUCCESS
            p.transition(State.FORWARDING if success else State.WAIT_FEEDBACK, tick)
            self.queue.schedule(tick + self.config.feedback_ticks, EventType.FEEDBACK, pid,
                                attempt=p.attempt_count, success=success)
            if success:
                self.queue.schedule(tick + self.config.forwarding_ticks, EventType.FORWARD_COMPLETE, pid)
        elif kind == EventType.FEEDBACK:
            attempt = event.detail['attempt']
            if p.attempts[attempt - 1].feedback_tick is not None:
                detail['ignored'] = 'duplicate_feedback'
            else:
                p.attempts[attempt - 1].feedback_tick = tick
                if not event.detail['success'] and p.current_state == State.WAIT_FEEDBACK:
                    if p.attempt_count >= self.config.max_attempts:
                        self.queue.schedule(tick, EventType.UNDELIVERED, pid, reason='all_attempts_failed')
                    else:
                        self.queue.schedule(tick, EventType.RETRY_PREP, pid)
        elif kind == EventType.RETRY_PREP:
            p.transition(State.RETRY_PREPARING, tick)
            self.queue.schedule(tick + self.config.preparation_ticks, EventType.PREP_COMPLETE, pid)
        elif kind == EventType.FORWARD_COMPLETE:
            if p.cqf_enqueue_tick is None and p.current_state in (State.FORWARDING, State.GATEWAY_TRANSIT):
                self.queue.schedule(tick, EventType.CQF_ENQUEUE, pid)
            else:
                detail['ignored'] = 'duplicate_or_terminal'
        elif kind == EventType.CQF_ENQUEUE:
            result = self.cqf.enqueue(pid, tick, self.config.wire_bits(p.spec.payload_bytes))
            detail.update(result)
            if 'rejected' in result:
                self.queue.schedule(tick, EventType.UNDELIVERED, pid, reason=result['rejected'])
            elif not result.get('duplicate'):
                p.cqf_enqueue_tick = tick
                p.transition(State.CQF_WAITING, tick)
                boundary = result['boundary_tick']
                if boundary not in self._gates:
                    self._gates.add(boundary)
                    self.queue.schedule(boundary, EventType.CQF_GATE, boundary_tick=boundary)
        elif kind == EventType.CQF_GATE:
            batch, ids = self.cqf.gate(tick)
            detail.update(batch=batch, packet_ids=list(ids))
            for packet_id in ids:
                self.queue.schedule(tick, EventType.CQF_START, packet_id, batch=batch)
        elif kind == EventType.CQF_START:
            p.cqf_service_tick = tick
            p.transition(State.CQF_SERVING, tick)
            self.queue.schedule(tick + self.config.cqf_cycle_ticks, EventType.CQF_COMPLETE, pid, batch=event.detail['batch'])
        elif kind == EventType.CQF_COMPLETE:
            self.cqf.complete(event.detail['batch'], pid)
            self.queue.schedule(tick, EventType.DELIVERED, pid)
        elif kind == EventType.DELIVERED:
            if p.delivered:
                detail['ignored'] = 'duplicate_delivery'
            else:
                p.transition(State.DELIVERED, tick)
                p.delivered, p.delivery_tick = True, tick
                p.on_time = meets_deadline(tick, p.deadline_tick)
                if not p.on_time:
                    p.deadline_missed = True
                    p.failure_reason = 'late_delivery'
        elif kind == EventType.DEADLINE_CHECK:
            if not meets_deadline(p.delivery_tick, p.deadline_tick):
                self.queue.schedule(tick, EventType.DEADLINE_MISS, pid)
        elif kind == EventType.DEADLINE_MISS:
            p.deadline_missed = True
            if not p.failure_reason:
                p.failure_reason = 'deadline_exceeded'
            if p.current_state in (State.PREPARING, State.RETRY_PREPARING, State.READY):
                self.queue.schedule(tick, EventType.UNDELIVERED, pid,
                                    reason=p.last_rejection or 'no_on_time_opportunity')
        elif kind == EventType.UNDELIVERED:
            if p.current_state not in (State.DELIVERED, State.UNDELIVERED):
                p.transition(State.UNDELIVERED, tick)
                p.failure_reason = event.detail['reason']
            else:
                detail['ignored'] = 'already_terminal'
        else:
            raise RuntimeError('event type lacks handler')
        self.log.append({'packet_id': pid, 'tick': tick, 'event': kind.value, 'priority': event.priority,
                         'state_before': before, 'state_after': p.current_state.value if p else None, 'detail': detail})

    def export(self):
        effective = asdict(self.config)
        effective['tb_failure_probability'] = str(self.config.tb_failure_probability)
        return {'profile_sha256': self.config.profile_sha256,
                'effective_integer_config': effective,
                'ticks_per_ms': self.config.ticks_per_ms, 'outcome_mode': 'deterministic_replay',
                'tb_failure_probability': str(self.config.tb_failure_probability),
                'admission_policy': 'fixed_generation_then_packet_id; no known-infeasible attempt',
                'metrics': self.metrics(), 'packets': {pid: asdict(p) for pid, p in sorted(self.packets.items())},
                'events': self.log, 'peak_cqf_buffer_packets': self.cqf.peak_buffer_packets}
