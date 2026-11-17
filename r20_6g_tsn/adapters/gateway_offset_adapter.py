"""Same G4 service, optional gateway release choice for EVERY baseline.

The offset is applied after the existing forwarding completes, before enqueue.
No UL opportunity, CQF clock/buffer/gate, packet state or outcome is replaced.
This is explicitly a proposed control-scope extension, separately audited.
"""
from dataclasses import asdict
from time import perf_counter_ns
from .scheduler_adapter import ScheduledSimulator
from ..baselines.fdrs_contract import GatewayContext, GatewayDecision
from ..model.event_engine import EventType


class GatewayScheduledSimulator(ScheduledSimulator):
    def __init__(self, config, scheduler, outcomes=None):
        super().__init__(config, scheduler, outcomes)
        self.gateway_decisions = []

    def _handle(self, event):
        if event.kind != EventType.CQF_ENQUEUE or event.detail.get('offset_already_applied'):
            return super()._handle(event)
        packet = self.packets[event.packet_id]
        c = self.config
        # Publish a legal temporal bound from static phase/service accounting.
        # This does not reveal occupancy or select an alternative to raw action.
        offset = 0
        while c.cqf_boundary(event.tick+offset*c.cqf_cycle_ticks)+c.cqf_cycle_ticks <= packet.deadline_tick:
            offset += 1
        context = GatewayContext(event.tick, packet.packet_id, packet.generation_tick,
                                 packet.deadline_tick, packet.spec.payload_bytes, packet.attempt_count,
                                 c.cqf_cycle_ticks, offset-1,
                                 'gateway_only' if packet.packet_id in self._gateway_entries else 'radio_then_gateway')
        function = getattr(self.scheduler, 'select_gateway', None)
        begin = perf_counter_ns()
        decision = function(context) if function else GatewayDecision(packet.packet_id, 0)
        elapsed = perf_counter_ns()-begin
        contract = getattr(self.scheduler, 'gateway_horizon', None)
        invalid = None
        if not isinstance(decision, GatewayDecision) or decision.packet_id != packet.packet_id:
            invalid = 'invalid_gateway_identity'
        elif type(decision.injection_offset) is not int:
            invalid = 'invalid_offset_type'
        elif decision.injection_offset < -1 or (contract is not None and decision.injection_offset > contract-2):
            invalid = 'invalid_offset_domain'
        # All policies share release authority. Late offsets are replayed as
        # late deliveries, NOT silently clamped or replaced with offset zero.
        proposed = decision.injection_offset if isinstance(decision, GatewayDecision) else None
        row = {'context': asdict(context), 'cpu_ns': elapsed, 'raw_decision': asdict(decision) if isinstance(decision, GatewayDecision) else repr(decision),
               'invalid_action': invalid, 'deadline_risk': type(proposed) is int and proposed > context.legal_latest_offset,
               'release_tick': event.tick+proposed*c.cqf_cycle_ticks if invalid is None and proposed >= 0 else None}
        self.gateway_decisions.append(row)
        if invalid or proposed == -1:
            self.queue.schedule(event.tick, EventType.UNDELIVERED, packet.packet_id,
                                reason=invalid or 'literature_policy_no_injection')
        elif proposed == 0:
            super()._handle(event)
        else:
            self.queue.schedule(row['release_tick'], EventType.CQF_ENQUEUE, packet.packet_id,
                                offset_already_applied=True, raw_injection_offset=proposed)
            self.log.append({'packet_id': packet.packet_id, 'tick': event.tick,
                             'event': 'gateway_policy_hold', 'priority': event.priority,
                             'state_before': packet.current_state.value, 'state_after': packet.current_state.value,
                             'detail': {'release_tick': row['release_tick'], 'injection_offset': proposed}})

    def report(self):
        result = super().report()
        result['gateway_decisions'] = self.gateway_decisions
        result['gateway_action_scope'] = 'explicit offset release extension; same authority for all policies'
        result['metrics']['invalid_gateway_actions'] = sum(d['invalid_action'] is not None for d in self.gateway_decisions)
        result['metrics']['offset_deadline_risks'] = sum(d['deadline_risk'] for d in self.gateway_decisions)
        result['gateway_decision_cost'] = {'calls': len(self.gateway_decisions),
            'total_cpu_ns': sum(d['cpu_ns'] for d in self.gateway_decisions),
            'cpu_excluded_from_event_ticks': True}
        return result
