"""Event-bucket exact successor to the reference causal CQF service."""

from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Any, Mapping

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import (
    CausalCqfSnapshot,
    CqfFrameState,
    _FrameState,
)


class EventBucketCqfService:
    """Exact CQF semantics without rescanning every pending frame per boundary."""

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
        self._buckets: dict[tuple[int, int], list[_FrameState]] = defaultdict(list)
        self._boundary_heap: list[int] = []
        self._known_boundaries: set[int] = set()
        if snapshot is not None:
            self.last_processed_boundary = snapshot.last_processed_boundary
            for frame in snapshot.frames:
                state = _FrameState.from_snapshot(frame)
                self.pending[state.message_id] = state
                self._schedule(state)

    def _schedule(self, state: _FrameState) -> None:
        boundary = int(state.next_boundary_tick)
        self._buckets[(boundary, int(state.next_hop_index))].append(state)
        if boundary not in self._known_boundaries:
            self._known_boundaries.add(boundary)
            heapq.heappush(self._boundary_heap, boundary)

    def _next_boundary(self) -> int:
        while self._boundary_heap:
            boundary = self._boundary_heap[0]
            if any((boundary, hop) in self._buckets for hop in range(self.max_hops)):
                return boundary
            heapq.heappop(self._boundary_heap)
            self._known_boundaries.discard(boundary)
        raise RuntimeError("pending CQF frames have no scheduled boundary")

    def add(self, spec: BASE.MessageSpec, gateway_entry_tick: int) -> None:
        if spec.message_id in self.pending or spec.message_id in self.deliveries or spec.message_id in self.dropped:
            raise ValueError(f"duplicate CQF message: {spec.message_id}")
        boundary = BASE.strict_next_boundary(int(gateway_entry_tick), self.phase, self.cycle)
        if self.last_processed_boundary is not None and boundary <= self.last_processed_boundary:
            raise ValueError("gateway arrival was added after its first eligible boundary had been processed")
        state = _FrameState(
            message_id=spec.message_id,
            class_id=spec.class_id,
            generation_tick=int(spec.generation_tick),
            deadline_tick=int(spec.deadline_tick),
            payload_bytes=int(spec.payload_bytes),
            hop_count=int(spec.hop_count),
            next_hop_index=0,
            next_boundary_tick=boundary,
        )
        self.pending[state.message_id] = state
        self._schedule(state)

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
        self._known_boundaries.discard(boundary)
        if self._boundary_heap and self._boundary_heap[0] == boundary:
            heapq.heappop(self._boundary_heap)
        for hop_index in range(self.max_hops):
            candidates = self._buckets.pop((boundary, hop_index), [])
            candidates.sort(key=lambda state: (state.deadline_tick, state.generation_tick, state.message_id))
            active = []
            for state in candidates:
                if boundary + (state.hop_count - hop_index) * self.cycle > state.deadline_tick:
                    self.pending.pop(state.message_id)
                    self.dropped[state.message_id] = (boundary, "deadline_hopeless")
                else:
                    active.append(state)
            selected: list[_FrameState] = []
            used_bits = 0
            stopped = False
            for state in active:
                wire_bits = 8 * (state.payload_bytes + 64)
                if wire_bits > self.bit_cap:
                    self.pending.pop(state.message_id)
                    self.dropped[state.message_id] = (boundary, "frame_exceeds_cycle_bit_budget")
                    continue
                if len(selected) >= self.frame_cap or used_bits + wire_bits > self.bit_cap:
                    stopped = True
                    break
                selected.append(state)
                used_bits += wire_bits
            selected_ids = {state.message_id for state in selected}
            for state in active:
                if state.message_id not in self.pending or state.message_id in selected_ids:
                    continue
                state.next_boundary_tick = boundary + self.cycle
                self._schedule(state)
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
                else:
                    self._schedule(state)
        self.last_processed_boundary = boundary

    def advance_to(self, cutoff_tick: int) -> None:
        cutoff = int(cutoff_tick)
        while self.pending:
            boundary = self._next_boundary()
            if boundary > cutoff:
                break
            self._process_boundary(boundary)

    def drain(self) -> None:
        while self.pending:
            self._process_boundary(self._next_boundary())
