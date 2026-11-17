"""Packet identity, explicit finite traces and guarded per-packet transitions."""
from dataclasses import dataclass, field
from enum import Enum
from .timebase import integer_tick


class State(str, Enum):
    GENERATED = 'generated'
    PREPARING = 'preparing'
    READY = 'ready'
    TRANSMITTING = 'transmitting'
    DECODING = 'decoding'
    WAIT_FEEDBACK = 'wait_feedback'
    RETRY_PREPARING = 'retry_preparing'
    FORWARDING = 'forwarding'
    CQF_WAITING = 'cqf_waiting'
    CQF_SERVING = 'cqf_serving'
    DELIVERED = 'delivered'
    UNDELIVERED = 'undelivered'
    GATEWAY_TRANSIT = 'gateway_transit'


ALLOWED = {
    State.GENERATED: {State.PREPARING, State.GATEWAY_TRANSIT},
    State.PREPARING: {State.READY, State.UNDELIVERED},
    State.READY: {State.TRANSMITTING, State.UNDELIVERED},
    State.TRANSMITTING: {State.DECODING},
    State.DECODING: {State.WAIT_FEEDBACK, State.FORWARDING},
    State.WAIT_FEEDBACK: {State.RETRY_PREPARING, State.UNDELIVERED},
    State.RETRY_PREPARING: {State.READY, State.UNDELIVERED},
    State.FORWARDING: {State.CQF_WAITING, State.UNDELIVERED},
    State.GATEWAY_TRANSIT: {State.CQF_WAITING, State.UNDELIVERED},
    State.CQF_WAITING: {State.CQF_SERVING, State.UNDELIVERED},
    State.CQF_SERVING: {State.DELIVERED},
    State.DELIVERED: set(), State.UNDELIVERED: set(),
}


@dataclass(frozen=True)
class PacketSpec:
    packet_id: str
    generation_tick: int
    deadline_duration_ticks: int
    payload_bytes: int = 20
    flow_id: str = 'flow0'
    ue_id: str = 'ue0'
    cell_id: str = 'cell0'

    def __post_init__(self):
        integer_tick(self.generation_tick)
        integer_tick(self.deadline_duration_ticks)
        if self.deadline_duration_ticks == 0 or type(self.payload_bytes) is not int or self.payload_bytes <= 0:
            raise ValueError('positive deadline and payload required')
        if any(type(v) is not str or not v for v in [self.packet_id, self.flow_id, self.ue_id, self.cell_id]):
            raise ValueError('nonempty string identities required')


@dataclass
class Attempt:
    number: int
    opportunity_id: str
    tx_start_tick: int
    tx_end_tick: int | None = None
    decode_tick: int | None = None
    feedback_tick: int | None = None
    success: bool | None = None


@dataclass
class Packet:
    spec: PacketSpec
    current_state: State = State.GENERATED
    attempts: list = field(default_factory=list)
    first_tx_tick: int | None = None
    retransmission_tick: int | None = None
    decode_tick: int | None = None
    ready_tick: int | None = None
    cqf_enqueue_tick: int | None = None
    cqf_service_tick: int | None = None
    delivery_tick: int | None = None
    delivered: bool = False
    on_time: bool = False
    deadline_missed: bool = False
    failure_reason: str | None = None
    last_rejection: str | None = None
    state_history: list = field(default_factory=list)

    @property
    def packet_id(self):
        return self.spec.packet_id

    @property
    def flow_id(self):
        return self.spec.flow_id

    @property
    def generation_tick(self):
        return self.spec.generation_tick

    @property
    def deadline_tick(self):
        return self.generation_tick + self.spec.deadline_duration_ticks

    @property
    def attempt_count(self):
        return len(self.attempts)

    def transition(self, target, tick):
        integer_tick(tick)
        if target not in ALLOWED[self.current_state]:
            raise ValueError(f'illegal packet transition {self.current_state.value} -> {target.value}')
        if self.state_history and tick < self.state_history[-1]['tick']:
            raise ValueError('packet history must be monotonic')
        self.state_history.append({'tick': tick, 'attempt': self.attempt_count,
                                   'before': self.current_state.value, 'after': target.value})
        self.current_state = target


def periodic_trace(config, count, *, start_tick=0):
    integer_tick(count)
    integer_tick(start_tick)
    return tuple(PacketSpec(f'flow0:{i:06d}', start_tick + i * config.traffic_period_ticks,
                            config.deadline_ticks, config.payload_bytes) for i in range(count))
