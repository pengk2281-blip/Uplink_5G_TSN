"""Causal estimated-debt primitives for the shadow-H2 VQ successor.

This module provides only technical building blocks.  It does not authorize or
run the prospective business experiment, and it never accepts realized hidden
event arrivals or actual CQF state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v2 import (
    EventBucketCqfService as CausalCqfService,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
    _sample_transition,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    action_vectors,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    ShadowH2Decision,
    _first_stage_successes,
    _placements,
    _stratified_public_draw,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import _check_deadline
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


CLASSES = ("A0", "A1", "B0", "B1", "E2")


def candidate_class_id(candidate: PublicCandidate) -> str:
    """Recover the registered class without adding privileged information."""

    identifier = str(candidate.candidate_id)
    if identifier.startswith("p:"):
        return identifier.split(":", 2)[1]
    if identifier.startswith("periodic-release:"):
        return identifier.split(":", 2)[1]
    if identifier.startswith(("e:", "belief-event:")):
        return "E2"
    if candidate.pool == "reported_event":
        return "E2"
    raise ValueError(f"cannot recover registered class from candidate {identifier!r}")


@dataclass
class EstimatedServiceDebt:
    """Estimated VQ driven only by source expectations and causal shadow service."""

    targets: Mapping[str, float]
    values: dict[str, float] = field(default_factory=dict)
    _credited_delivery_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        unknown = set(self.targets) - set(CLASSES)
        if unknown:
            raise ValueError(f"unknown debt classes: {sorted(unknown)}")
        if any(not 0.0 <= float(value) <= 1.0 for value in self.targets.values()):
            raise ValueError("service targets must lie in [0,1]")
        for class_id in CLASSES:
            self.values.setdefault(class_id, 0.0)

    def update(
        self,
        shadow: VirtualGatewayShadow,
        *,
        observation_tick: int,
        expected_arrivals: Mapping[str, float],
        reconstructed_service: CausalCqfService | None = None,
    ) -> dict[str, float]:
        if set(expected_arrivals) - set(CLASSES):
            raise ValueError("expected arrivals contain an unregistered class")
        if any(float(value) < 0.0 for value in expected_arrivals.values()):
            raise ValueError("expected arrivals must be nonnegative")

        service = (
            reconstructed_service
            if reconstructed_service is not None
            else shadow._rebuild(int(observation_tick))
        )
        newly_credited = {class_id: 0 for class_id in CLASSES}
        # _confirmed contains only locally decoded messages and static metadata;
        # it is not downstream telemetry.  The delivery time comes from the
        # deterministic virtual shadow rebuilt at the current observation tick.
        confirmed = shadow._confirmed
        for message_id, delivery_tick in service.deliveries.items():
            if message_id in self._credited_delivery_ids:
                continue
            spec = confirmed[message_id].spec
            if int(delivery_tick) <= int(spec.deadline_tick):
                newly_credited[str(spec.class_id)] += 1
            self._credited_delivery_ids.add(message_id)

        for class_id in CLASSES:
            obligation = float(self.targets.get(class_id, 0.0)) * float(
                expected_arrivals.get(class_id, 0.0)
            )
            self.values[class_id] = max(
                0.0, float(self.values[class_id]) + obligation - newly_credited[class_id]
            )
        return dict(self.values)

    def weights(self, utility_v: float) -> dict[str, float]:
        if float(utility_v) <= 0.0:
            raise ValueError("utility V must be positive")
        return {
            class_id: float(utility_v) + float(self.values[class_id])
            for class_id in CLASSES
        }


@dataclass
class CausalVqH2Selector:
    """Stateful causal adapter with the same call surface as shadow H2."""

    targets: Mapping[str, float]
    utility_v: float
    arrival_family: str
    beta_expected_arrivals: Sequence[float] = ()
    poisson_expected_arrivals: float = 10.0
    debt: EstimatedServiceDebt = field(init=False)
    calls: int = 0
    debt_trace: list[dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.debt = EstimatedServiceDebt(self.targets)
        if self.arrival_family not in ("BETA10000", "POISSON10"):
            raise ValueError("unsupported registered arrival family")
        if self.arrival_family == "BETA10000" and not self.beta_expected_arrivals:
            raise ValueError("Beta selector requires the source-known expected profile")

    @staticmethod
    def _periodic_expected(epoch: int) -> dict[str, float]:
        return {
            "A0": float(epoch % 2 == 0),
            "A1": float(epoch % 2 == 1),
            "B0": float(epoch % 4 == 0),
            "B1": float(epoch % 4 == 2),
        }

    def _expected_arrivals(self, epoch: int) -> dict[str, float]:
        expected = self._periodic_expected(epoch)
        if self.arrival_family == "BETA10000":
            event = (
                float(self.beta_expected_arrivals[epoch])
                if 0 <= epoch < len(self.beta_expected_arrivals) else 0.0
            )
        else:
            event = float(self.poisson_expected_arrivals)
        expected["E2"] = event
        return expected

    def __call__(self, shadow: VirtualGatewayShadow, candidates, **kwargs) -> ShadowH2Decision:
        epoch = int(kwargs["decision_epoch"])
        values = self.debt.update(
            shadow,
            observation_tick=int(kwargs["observation_tick"]),
            expected_arrivals=self._expected_arrivals(epoch),
        )
        self.calls += 1
        self.debt_trace.append(values)
        kwargs.pop("executor", None)  # v1 interface compatibility; VQ successor is serial-exact.
        return select_vq_shadow_h2(
            shadow,
            candidates,
            class_weights=self.debt.weights(self.utility_v),
            **kwargs,
        )


def _projected_addition(
    candidate: PublicCandidate,
    placement: Mapping[str, Any],
    stage: int,
    application_epoch: int,
    protocol: Mapping[str, Any],
    adapter: Mapping[str, Any],
    payload_bytes: int,
) -> tuple[BASE.MessageSpec, int, int]:
    pair_ends = protocol["resource_and_time_geometry"]["pair_end_ticks"]
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    tx_end = int(application_epoch) * 30720 + int(
        pair_ends[int(placement["pair_end_exclusive"]) - 1]
    )
    gateway_entry = tx_end + int(processing["decode"]) + int(
        processing["radio_to_gateway_forward"]
    )
    spec = BASE.MessageSpec(
        f"vq-h2s{stage}:{candidate.candidate_id}:a{candidate.attempt}",
        candidate_class_id(candidate),
        "event" if candidate.pool == "reported_event" else "periodic",
        int(candidate.generation_epoch) * 30720,
        int(candidate.deadline_tick),
        int(payload_bytes),
        int(candidate.hop_count),
    )
    return spec, gateway_entry, int(candidate.deadline_tick)


def _weighted_second_values(
    shadow: VirtualGatewayShadow,
    first_candidates: Sequence[PublicCandidate],
    first_action: Sequence[str],
    second_candidates: Sequence[PublicCandidate],
    second_actions: Sequence[Sequence[str]],
    *,
    observation_tick: int,
    first_application_epoch: int,
    second_application_epoch: int,
    first_quantile: float,
    second_sample_count: int,
    protocol: Mapping[str, Any],
    adapter: Mapping[str, Any],
    payload_bytes: int,
    namespace: str,
    tape_index: int,
    decision_epoch: int,
    class_weights: Mapping[str, float],
    deadline_monotonic: float | None,
) -> tuple[float, ...]:
    _check_deadline(deadline_monotonic)
    base = shadow._rebuild(observation_tick)
    snapshot = base.snapshot()
    first_service = CausalCqfService(adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]), snapshot)
    classes = {frame.message_id: frame.class_id for frame in snapshot.frames}
    deadlines = {frame.message_id: frame.deadline_tick for frame in snapshot.frames}
    for candidate, placement in _first_stage_successes(
        first_candidates, first_action, sample_quantile=first_quantile,
        decision_epoch=decision_epoch, protocol=protocol, namespace=namespace,
        tape_index=tape_index,
    ):
        spec, entry, deadline = _projected_addition(
            candidate, placement, 1, first_application_epoch, protocol, adapter, payload_bytes
        )
        first_service.add(spec, entry)
        classes[spec.message_id] = spec.class_id
        deadlines[spec.message_id] = deadline
    first_service.advance_to(int(second_application_epoch) * 30720)
    prefix_value = sum(
        float(class_weights[classes[mid]])
        for mid, delivery in first_service.deliveries.items()
        if delivery <= deadlines[mid]
    )
    prefix_snapshot = first_service.snapshot()
    pending_classes = {frame.message_id: frame.class_id for frame in prefix_snapshot.frames}
    pending_deadlines = {frame.message_id: frame.deadline_tick for frame in prefix_snapshot.frames}
    placements_by_action = tuple(
        _placements(second_candidates, action, protocol) for action in second_actions
    )
    prepared_by_action = tuple(tuple(
        (
            second_candidates[int(placement["ordinal"])],
            placement,
            _projected_addition(
                second_candidates[int(placement["ordinal"])], placement, 2,
                second_application_epoch, protocol, adapter, payload_bytes,
            ),
        )
        for placement in placements
    ) for placements in placements_by_action)
    draws = {
        (candidate.candidate_id, int(candidate.attempt), sample): _stratified_public_draw(
            namespace, tape_index, decision_epoch, first_quantile,
            candidate, sample, second_sample_count,
        )
        for candidate in second_candidates
        for sample in range(second_sample_count)
    }
    scenario_values: dict[tuple, float] = {}
    values = []
    for prepared in prepared_by_action:
        samples = []
        for sample in range(second_sample_count):
            additions = tuple(
                addition
                for candidate, placement, addition in prepared
                if draws[(candidate.candidate_id, int(candidate.attempt), sample)]
                < candidate.probability(str(placement["profile_id"]))
            )
            signature = tuple(
                (spec.message_id, entry, deadline) for spec, entry, deadline in additions
            )
            cached = scenario_values.get(signature)
            if cached is None:
                service = CausalCqfService(
                    adapter,
                    int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]),
                    prefix_snapshot,
                )
                sample_classes = dict(pending_classes)
                sample_deadlines = dict(pending_deadlines)
                for spec, entry, deadline in additions:
                    service.add(spec, entry)
                    sample_classes[spec.message_id] = spec.class_id
                    sample_deadlines[spec.message_id] = deadline
                service.drain()
                cached = prefix_value + sum(
                    float(class_weights[sample_classes[mid]])
                    for mid, delivery in service.deliveries.items()
                    if delivery <= sample_deadlines[mid]
                )
                scenario_values[signature] = cached
            samples.append(cached)
        values.append(sum(samples) / len(samples))
    return tuple(values)


def select_vq_shadow_h2(
    shadow: VirtualGatewayShadow,
    candidates: Sequence[PublicCandidate],
    *, observation_tick: int, decision_epoch: int, protocol: Mapping[str, Any],
    adapter: Mapping[str, Any], quantiles: Sequence[float], second_sample_count: int,
    future_periodic: Sequence[PublicCandidate], event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...], payload_bytes: int,
    namespace: str, tape_index: int, class_weights: Mapping[str, float],
    deadline_monotonic: float | None = None,
) -> ShadowH2Decision:
    if set(class_weights) != set(CLASSES):
        raise ValueError("class weights must cover exactly the five registered classes")
    if any(float(value) <= 0.0 for value in class_weights.values()):
        raise ValueError("class weights must be positive")
    actions = action_vectors(protocol)
    values_by_action = [[] for _ in actions]
    for first_index, first_action in enumerate(actions):
        for quantile in quantiles:
            _check_deadline(deadline_monotonic)
            transitioned = _sample_transition(
                candidates, first_action, float(quantile), decision_epoch, protocol,
                namespace, tape_index, future_periodic, event_report_mean,
                future_event_probabilities,
            )
            second_values = _weighted_second_values(
                shadow, candidates, first_action, transitioned, actions,
                observation_tick=observation_tick,
                first_application_epoch=decision_epoch + 1,
                second_application_epoch=decision_epoch + 2,
                first_quantile=float(quantile),
                second_sample_count=int(second_sample_count), protocol=protocol,
                adapter=adapter, payload_bytes=int(payload_bytes), namespace=namespace,
                tape_index=int(tape_index), decision_epoch=int(decision_epoch),
                class_weights=class_weights, deadline_monotonic=deadline_monotonic,
            )
            values_by_action[first_index].append(max(second_values))
    values = [sum(rows) / len(rows) for rows in values_by_action]
    selected = max(range(len(actions)), key=lambda index: (values[index], -index))
    sequences = len(actions) * len(tuple(quantiles)) * len(actions)
    return ShadowH2Decision(
        selected, actions[selected], values[selected], tuple(values), sequences,
        sequences * int(second_sample_count),
    )
