"""Exact incremental CQF reference engine for a virtual gateway shadow.

This module is an implementation/validation primitive, not an online
observation contract.  Its state must never be populated from actual gateway
occupancy or future delivery outcomes when used by a controller.  The virtual
shadow wrapper owns the causal reconstruction boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE


@dataclass(frozen=True)
class CqfFrameState:
    message_id: str
    class_id: str
    generation_tick: int
    deadline_tick: int
    payload_bytes: int
    hop_count: int
    next_hop_index: int
    next_boundary_tick: int


@dataclass(frozen=True)
class CausalCqfSnapshot:
    last_processed_boundary: int | None
    frames: tuple[CqfFrameState, ...]


@dataclass
class _FrameState:
    message_id: str
    class_id: str
    generation_tick: int
    deadline_tick: int
    payload_bytes: int
    hop_count: int
    next_hop_index: int
    next_boundary_tick: int

    @classmethod
    def from_snapshot(cls, frame: CqfFrameState) -> "_FrameState":
        return cls(**frame.__dict__)

    def frozen(self) -> CqfFrameState:
        return CqfFrameState(**self.__dict__)


class CausalCqfService:
    """CQF state advanced through supplied arrivals and exact CQF boundaries."""

    def __init__(self, adapter: Mapping[str, Any], phase_tick: int, snapshot: CausalCqfSnapshot | None = None):
        tsn = adapter["tsn_adapter"]
        self.cycle = int(tsn["cycle_ticks"])
        self.phase = int(phase_tick)
        if not 0 <= self.phase < self.cycle:
            raise ValueError("phase must lie inside one CQF cycle")
        self.frame_cap = int(tsn["per_switch_frame_count_cap"])
        self.bit_cap = int(tsn["cycle_bit_budget"])
        self.max_hops = max(int(value) for value in tsn["hop_count_classes"])
        self.pending: dict[str, _FrameState] = {}
        self.records: list[BASE.CqfServiceRecord] = []
        self.deliveries: dict[str, int] = {}
        self.dropped: dict[str, tuple[int, str]] = {}
        self.last_processed_boundary: int | None = None
        if snapshot is not None:
            self.last_processed_boundary = snapshot.last_processed_boundary
            self.pending = {frame.message_id: _FrameState.from_snapshot(frame) for frame in snapshot.frames}

    def clone(self) -> "CausalCqfService":
        return CausalCqfService(self.adapter_view(), self.phase, self.snapshot())

    def adapter_view(self) -> dict[str, Any]:
        return {
            "tsn_adapter": {
                "cycle_ticks": self.cycle,
                "per_switch_frame_count_cap": self.frame_cap,
                "cycle_bit_budget": self.bit_cap,
                "hop_count_classes": list(range(1, self.max_hops + 1)),
            }
        }

    def add(self, spec: BASE.MessageSpec, gateway_entry_tick: int) -> None:
        if spec.message_id in self.pending or spec.message_id in self.deliveries or spec.message_id in self.dropped:
            raise ValueError(f"duplicate CQF message: {spec.message_id}")
        boundary = BASE.strict_next_boundary(int(gateway_entry_tick), self.phase, self.cycle)
        if self.last_processed_boundary is not None and boundary <= self.last_processed_boundary:
            raise ValueError("gateway arrival was added after its first eligible boundary had been processed")
        self.pending[spec.message_id] = _FrameState(
            message_id=spec.message_id,
            class_id=spec.class_id,
            generation_tick=int(spec.generation_tick),
            deadline_tick=int(spec.deadline_tick),
            payload_bytes=int(spec.payload_bytes),
            hop_count=int(spec.hop_count),
            next_hop_index=0,
            next_boundary_tick=boundary,
        )

    def snapshot(self) -> CausalCqfSnapshot:
        frames = tuple(sorted(
            (state.frozen() for state in self.pending.values()),
            key=lambda item: (
                item.next_boundary_tick, item.next_hop_index,
                item.deadline_tick, item.generation_tick, item.message_id,
            ),
        ))
        return CausalCqfSnapshot(self.last_processed_boundary, frames)

    def _process_boundary(self, boundary: int) -> None:
        for hop_index in range(self.max_hops):
            candidates = sorted(
                (
                    state for state in self.pending.values()
                    if state.next_hop_index == hop_index and state.next_boundary_tick <= boundary
                ),
                key=lambda state: (state.deadline_tick, state.generation_tick, state.message_id),
            )
            hopeless = [
                state for state in candidates
                if boundary + (state.hop_count - hop_index) * self.cycle > state.deadline_tick
            ]
            for state in hopeless:
                self.pending.pop(state.message_id)
                self.dropped[state.message_id] = (boundary, "deadline_hopeless")
            candidates = [state for state in candidates if state.message_id in self.pending]
            selected: list[_FrameState] = []
            used_bits = 0
            for state in candidates:
                wire_bits = 8 * (state.payload_bytes + 64)
                if wire_bits > self.bit_cap:
                    self.pending.pop(state.message_id)
                    self.dropped[state.message_id] = (boundary, "frame_exceeds_cycle_bit_budget")
                    continue
                if len(selected) >= self.frame_cap or used_bits + wire_bits > self.bit_cap:
                    break
                selected.append(state)
                used_bits += wire_bits
            selected_ids = {state.message_id for state in selected}
            for state in candidates:
                if state.message_id in self.pending and state.message_id not in selected_ids:
                    state.next_boundary_tick = boundary + self.cycle
            for state in selected:
                completion = boundary + self.cycle
                self.records.append(BASE.CqfServiceRecord(
                    state.message_id, hop_index, boundary, completion
                ))
                state.next_hop_index += 1
                state.next_boundary_tick = completion
                if state.next_hop_index == state.hop_count:
                    self.pending.pop(state.message_id)
                    self.deliveries[state.message_id] = completion
        self.last_processed_boundary = boundary

    def advance_to(self, cutoff_tick: int) -> None:
        cutoff = int(cutoff_tick)
        while self.pending:
            boundary = min(state.next_boundary_tick for state in self.pending.values())
            if boundary > cutoff:
                break
            if self.last_processed_boundary is not None and boundary <= self.last_processed_boundary:
                boundary = self.last_processed_boundary + self.cycle
            self._process_boundary(boundary)

    def drain(self) -> None:
        while self.pending:
            boundary = min(state.next_boundary_tick for state in self.pending.values())
            if self.last_processed_boundary is not None and boundary <= self.last_processed_boundary:
                boundary = self.last_processed_boundary + self.cycle
            self._process_boundary(boundary)


def batch_equivalence(
    specs: Iterable[BASE.MessageSpec],
    gateway_entries: Mapping[str, int],
    adapter: Mapping[str, Any],
    phase_tick: int,
) -> dict[str, Any]:
    """Compare the successor with the frozen batch implementation."""

    states = {spec.message_id: BASE._new_state(spec, dict(adapter)) for spec in specs}
    for message_id, tick in gateway_entries.items():
        states[message_id].gateway_entry_tick = int(tick)
    batch_records, batch_deliveries = BASE.schedule_cqf(states, dict(adapter), int(phase_tick))
    causal = CausalCqfService(adapter, int(phase_tick))
    for message_id, tick in sorted(gateway_entries.items(), key=lambda item: (item[1], item[0])):
        causal.add(states[message_id].spec, int(tick))
    causal.drain()
    record_key = lambda row: (row.message_id, row.hop_index, row.service_boundary_tick, row.completion_tick)
    batch_set = tuple(sorted((record_key(row) for row in batch_records)))
    causal_set = tuple(sorted((record_key(row) for row in causal.records)))
    return {
        "records_equal": batch_set == causal_set,
        "deliveries_equal": dict(batch_deliveries) == causal.deliveries,
        "batch_record_count": len(batch_set),
        "causal_record_count": len(causal_set),
        "batch_delivery_count": len(batch_deliveries),
        "causal_delivery_count": len(causal.deliveries),
        "batch_deliveries": dict(batch_deliveries),
        "causal_deliveries": dict(causal.deliveries),
    }
