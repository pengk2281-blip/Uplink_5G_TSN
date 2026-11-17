"""Causal virtual gateway shadow for profile-action evaluation.

The shadow is reconstructed at the gNB from locally known message metadata,
completed decode results, and static CQF parameters.  It never consumes actual
gateway occupancy, downstream delivery results, or future radio outcomes.
The exact incremental CQF engine is used only as the shadow's deterministic
transition model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfService
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import keyed_uniform
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import PublicCandidate
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    pack_requests,
)


@dataclass(frozen=True)
class ConfirmedShadowArrival:
    spec: BASE.MessageSpec
    decode_tick: int
    known_tick: int


@dataclass(frozen=True)
class ShadowObservation:
    observation_tick: int
    pending_frames: int
    pending_wire_bits: int
    pending_by_class: tuple[tuple[str, int], ...]
    earliest_deadline_tick: int | None
    next_boundary_tick: int | None


@dataclass(frozen=True)
class ShadowActionScore:
    mean_total_timely: float
    mean_new_timely: float
    mean_existing_timely: float
    mean_shadow_drops: float
    placed: int
    samples: int

    def key(self, action_index: int) -> tuple[float, float, float, int, int]:
        return (
            self.mean_total_timely,
            self.mean_new_timely,
            -self.mean_shadow_drops,
            self.placed,
            -action_index,
        )


class VirtualGatewayShadow:
    """Decision-local shadow queue reconstructed without gateway telemetry."""

    def __init__(
        self,
        adapter: Mapping[str, Any],
        phase_tick: int,
        *,
        payload_bytes: int,
    ) -> None:
        if payload_bytes <= 0:
            raise ValueError("payload_bytes must be positive")
        self._adapter = adapter
        self._phase_tick = int(phase_tick)
        self._payload_bytes = int(payload_bytes)
        self._forwarding_ticks = int(
            adapter["time_adapter"]["retained_m0_processing_ticks"]["radio_to_gateway_forward"]
        )
        self._confirmed: dict[str, ConfirmedShadowArrival] = {}

    def observe_confirmed_success(
        self,
        spec: BASE.MessageSpec,
        *,
        decode_tick: int,
        known_tick: int | None = None,
    ) -> None:
        """Record a locally decoded TB; no downstream outcome is accepted."""

        known = int(decode_tick if known_tick is None else known_tick)
        if int(decode_tick) < 0 or known < int(decode_tick):
            raise ValueError("success cannot be known before decode completion")
        row = ConfirmedShadowArrival(spec, int(decode_tick), known)
        previous = self._confirmed.get(spec.message_id)
        if previous is not None and previous != row:
            raise ValueError("confirmed shadow arrival changed")
        self._confirmed[spec.message_id] = row

    def _rebuild(self, observation_tick: int) -> CausalCqfService:
        cutoff = int(observation_tick)
        service = CausalCqfService(self._adapter, self._phase_tick)
        known = sorted(
            (row for row in self._confirmed.values() if row.known_tick <= cutoff),
            key=lambda row: (row.decode_tick, row.spec.message_id),
        )
        for row in known:
            service.add(row.spec, row.decode_tick + self._forwarding_ticks)
        service.advance_to(cutoff)
        return service

    def observation(self, observation_tick: int) -> ShadowObservation:
        service = self._rebuild(observation_tick)
        frames = service.snapshot().frames
        counts = Counter(frame.class_id for frame in frames)
        return ShadowObservation(
            observation_tick=int(observation_tick),
            pending_frames=len(frames),
            pending_wire_bits=sum(8 * (frame.payload_bytes + 64) for frame in frames),
            pending_by_class=tuple(sorted(counts.items())),
            earliest_deadline_tick=min((frame.deadline_tick for frame in frames), default=None),
            next_boundary_tick=min((frame.next_boundary_tick for frame in frames), default=None),
        )

    def project_action(
        self,
        candidates: Sequence[PublicCandidate],
        action: Sequence[str],
        *,
        observation_tick: int,
        application_epoch: int,
        protocol: Mapping[str, Any],
        sample_count: int,
        namespace: str,
        tape_index: int,
        decision_epoch: int,
    ) -> ShadowActionScore:
        """Project an action using common public-probability success branches."""

        if sample_count < 1:
            raise ValueError("sample_count must be positive")
        base = self._rebuild(observation_tick)
        snapshot = base.snapshot()
        requests = tuple(
            Request(item.pool, item.deadline_tick, index)
            for index, item in enumerate(candidates)
        )
        placements = pack_requests(requests, action, protocol)
        by_ordinal = {index: item for index, item in enumerate(candidates)}
        pair_ends = protocol["resource_and_time_geometry"]["pair_end_ticks"]
        processing = self._adapter["time_adapter"]["retained_m0_processing_ticks"]
        existing_ids = {frame.message_id for frame in snapshot.frames}
        totals: list[float] = []
        new_totals: list[float] = []
        existing_totals: list[float] = []
        drops: list[float] = []
        for sample in range(sample_count):
            service = CausalCqfService(self._adapter, self._phase_tick, snapshot)
            new_ids: set[str] = set()
            deadlines = {frame.message_id: frame.deadline_tick for frame in snapshot.frames}
            for placement in placements:
                candidate = by_ordinal[int(placement["ordinal"])]
                profile_id = str(placement["profile_id"])
                draw = keyed_uniform(
                    namespace,
                    tape_index,
                    "virtual-gateway-shadow",
                    int(decision_epoch),
                    int(sample),
                    candidate.candidate_id,
                    int(candidate.attempt),
                )
                if draw >= candidate.probability(profile_id):
                    continue
                tx_end = (
                    int(application_epoch) * 30720
                    + int(pair_ends[int(placement["pair_end_exclusive"]) - 1])
                )
                decode_tick = tx_end + int(processing["decode"])
                projected_id = f"projected:{candidate.candidate_id}:a{candidate.attempt}"
                spec = BASE.MessageSpec(
                    projected_id,
                    candidate.pool,
                    "event" if candidate.pool == "reported_event" else "periodic",
                    int(candidate.generation_epoch) * 30720,
                    int(candidate.deadline_tick),
                    self._payload_bytes,
                    int(candidate.hop_count),
                )
                service.add(spec, decode_tick + self._forwarding_ticks)
                new_ids.add(projected_id)
                deadlines[projected_id] = int(candidate.deadline_tick)
            service.drain()
            timely = {
                message_id
                for message_id, delivery in service.deliveries.items()
                if delivery <= deadlines[message_id]
            }
            totals.append(float(len(timely)))
            new_totals.append(float(len(timely & new_ids)))
            existing_totals.append(float(len(timely & existing_ids)))
            drops.append(float(len(service.dropped)))
        return ShadowActionScore(
            mean_total_timely=sum(totals) / sample_count,
            mean_new_timely=sum(new_totals) / sample_count,
            mean_existing_timely=sum(existing_totals) / sample_count,
            mean_shadow_drops=sum(drops) / sample_count,
            placed=len(placements),
            samples=sample_count,
        )

