"""Fixed exogenous sources and one-hop endpoint for the JointFlow mixed successor.

All API times are integer nanoseconds.  A wireless delivery's timestamp is
gateway ingress after wireless decode/forward processing; this module does
not apply that processing a second time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from typing import Iterable, Literal

import numpy as np

from r20_6g_tsn.model.cqf_service import CQFService
from r20_6g_tsn.model.timebase import integer_tick
from r20_6g_tsn.research.jf_r20_vq_su_endpoint_timing_diagnostic_v1 import strict_next_boundary


MS_NS = 1_000_000
CQF_CYCLE_NS = 125_000
FRAME_BYTES = 40
WIRE_OVERHEAD_BYTES = 64
WIRE_NS_PER_BIT = 10  # 100 Mbit/s, exact.
SOURCE_FRAMES = 1000
EVENT_DEVICES = 10_000
PERIODS_MS = (4, 5, 6, 7, 8, 9, 4, 5, 6, 7)
SENSOR_NS = 3_000
DS_TT_NS = 5_000
PLC_NS = 1_007_000


@dataclass(frozen=True)
class Message:
    mid: str
    kind: Literal["event", "periodic"]
    ue: int
    generated_ns: int
    ready_ns: int
    deadline_ns: int
    payload_bytes: int


@dataclass(frozen=True)
class Receipt:
    admitted: bool
    completion_ns: int | None
    on_time: bool
    reason: str
    open_admitted: bool
    open_completion_ns: int | None
    open_on_time: bool
    open_reason: str


def _wire_bits(message: Message) -> int:
    return (message.payload_bytes + WIRE_OVERHEAD_BYTES) * 8


def _endpoint_processing_ns(message: Message) -> int:
    return PLC_NS if message.kind == "periodic" else 0


def _validate_frames(frames: int) -> None:
    if type(frames) is not int or not 1 <= frames <= SOURCE_FRAMES:
        raise ValueError("frames must be a positive prefix of the fixed 1000-subframe source")


def periodic_calendar(frames: int = SOURCE_FRAMES) -> tuple[Message, ...]:
    """Return the public synchronized release calendar, including the first update at zero."""
    _validate_frames(frames)
    ingress_ns = SENSOR_NS + (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT + DS_TT_NS
    output = []
    for ue, period in enumerate(PERIODS_MS):
        for frame in range(0, frames, period):
            start = frame * MS_NS
            output.append(Message(f"p:{ue}:{frame}", "periodic", ue, start,
                                  start + ingress_ns, start + 4 * MS_NS, FRAME_BYTES))
    return tuple(sorted(output, key=lambda m: (m.generated_ns, m.ue)))


def build_workload(family: str, seed: int, frames: int = SOURCE_FRAMES) -> tuple[Message, ...]:
    """Materialize paired arrivals. Short runs return prefixes of the same full source.

    Beta uses one draw for each event device, so it never loses population to
    density rounding. Poisson has mean ten per subframe and samples distinct
    UEs within a subframe. The four equiprobable generation slots use the
    original reproduction's within-frame convention for both families.
    """
    _validate_frames(frames)
    if family not in {"beta", "poisson"}:
        raise ValueError("family must be beta or poisson")
    noise = np.random.SeedSequence([seed, int(family == "poisson")]).spawn(3)
    count_rng, slot_rng, ue_rng = (np.random.default_rng(child) for child in noise)
    output = list(periodic_calendar(frames))

    def add_event(frame: int, slot: int, device: int) -> None:
        ue = len(PERIODS_MS) + device
        generation = frame * MS_NS + slot * CQF_CYCLE_NS
        output.append(Message(f"e:{ue}:{frame}", "event", ue, generation, generation,
                              generation + 2 * MS_NS, FRAME_BYTES))

    if family == "beta":
        epochs = np.floor(count_rng.beta(3, 4, EVENT_DEVICES) * SOURCE_FRAMES).astype(int)
        slots = slot_rng.integers(4, size=EVENT_DEVICES)
        for device in np.flatnonzero(epochs < frames):
            add_event(int(epochs[device]), int(slots[device]), int(device))
    else:
        for frame in range(frames):
            count = int(count_rng.poisson(10))
            devices = ue_rng.choice(EVENT_DEVICES, size=count, replace=False)
            for slot, device in zip(slot_rng.integers(4, size=count), devices):
                add_event(frame, int(slot), int(device))
    return tuple(sorted(output, key=lambda m: (m.generated_ns, m.mid)))


class _EndpointConfig:
    cqf_phase_ticks = 0
    cqf_cycle_ticks = CQF_CYCLE_NS
    cqf_buffer_packets = 3
    cqf_gate_packets = 3
    cqf_cycle_bits = CQF_CYCLE_NS // WIRE_NS_PER_BIT

    @staticmethod
    def cqf_boundary(tick: int) -> int:
        return strict_next_boundary(tick, 0, CQF_CYCLE_NS)


def earliest_completion_ns(message: Message, ingress_ns: int) -> int:
    """Optimistic empty-port completion including the actual wire and endpoint."""
    integer_tick(ingress_ns)
    return (_EndpointConfig.cqf_boundary(ingress_ns) +
            _wire_bits(message) * WIRE_NS_PER_BIT + _endpoint_processing_ns(message))


@lru_cache(maxsize=32_768)
def _tie_rank(message_id: str) -> bytes:
    # Fixed exogenous total order for ingress at exactly the same nanosecond;
    # lexicographic message IDs alone would serve one entire class first.
    return sha256(("jf-mixed-cqf-ingress-v1:" + message_id).encode()).digest()


def _outcome(message: Message, completion: int | None) -> tuple[bool, str]:
    if completion is None:
        return False, "cqf_buffer_overflow"
    if completion <= message.deadline_ns:
        return True, "on_time"
    return False, "late"


def cqf_settle(deliveries: Iterable[tuple[Message, int]]) -> dict[str, Receipt]:
    """Settle unique wireless receipts using actual arrivals for gated and open service.

    Each finite CQF collecting queue has room for three frames. The open FIFO
    has three waiting places plus any frame already being transmitted. Both
    serialize at 100 Mbit/s and use the same class-blind order for clock ties.
    No evaluator deadline, live UE queue, or future arrival orders the port.
    """
    ordered = sorted(deliveries, key=lambda row: (row[1], _tie_rank(row[0].mid), row[0].mid))
    port = CQFService(_EndpointConfig())
    open_tails: deque[int] = deque()
    receipts: dict[str, Receipt] = {}
    for boundary, group in groupby(ordered, key=lambda row: port.config.cqf_boundary(row[1])):
        messages: dict[str, Message] = {}
        open_results: dict[str, int | None] = {}
        for message, ingress in group:
            integer_tick(ingress)
            if ingress < message.ready_ns:
                raise ValueError(f"gateway ingress before wireless readiness: {message.mid}")
            if message.mid in messages or message.mid in receipts:
                raise ValueError(f"duplicate wireless receipt: {message.mid}")
            if message.payload_bytes != FRAME_BYTES:
                raise ValueError("this fixed-packet successor requires a 40-byte payload")
            messages[message.mid] = message
            bits = _wire_bits(message)
            port.enqueue(message.mid, ingress, bits)
            while open_tails and open_tails[0] <= ingress:
                open_tails.popleft()
            if len(open_tails) >= port.config.cqf_buffer_packets + 1:
                open_results[message.mid] = None
            else:
                start = max(ingress, open_tails[-1]) if open_tails else ingress
                tail = start + bits * WIRE_NS_PER_BIT
                open_tails.append(tail)
                open_results[message.mid] = tail + _endpoint_processing_ns(message)

        batch, members = port.gate(boundary)
        gated_results = {}
        tail = boundary
        for mid in members:
            message = messages[mid]
            tail += _wire_bits(message) * WIRE_NS_PER_BIT
            gated_results[mid] = tail + _endpoint_processing_ns(message)
            port.complete(batch, mid)
        for mid, message in messages.items():
            closed = gated_results.get(mid)
            opened = open_results[mid]
            on_time, reason = _outcome(message, closed)
            open_on_time, open_reason = _outcome(message, opened)
            if opened is None:
                open_reason = "open_buffer_overflow"
            receipts[mid] = Receipt(closed is not None, closed, on_time, reason,
                                    opened is not None, opened, open_on_time, open_reason)
    return receipts
