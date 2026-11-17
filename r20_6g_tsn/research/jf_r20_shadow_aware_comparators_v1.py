"""Deployable virtual-shadow CE and bounded two-epoch planning comparators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfService
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import keyed_uniform
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
    _sample_transition,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    action_vectors,
    pack_requests,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import (
    ShadowActionScore,
    VirtualGatewayShadow,
)


@dataclass(frozen=True)
class ShadowCeDecision:
    action_index: int
    action: tuple[str, ...]
    score: ShadowActionScore
    action_scores: tuple[ShadowActionScore, ...]


@dataclass(frozen=True)
class ShadowH2Decision:
    action_index: int
    action: tuple[str, ...]
    value: float
    first_action_values: tuple[float, ...]
    sequence_evaluations: int
    cqf_sample_paths: int


def select_shadow_ce(
    shadow: VirtualGatewayShadow,
    candidates: Sequence[PublicCandidate],
    *,
    observation_tick: int,
    application_epoch: int,
    protocol: Mapping[str, Any],
    sample_count: int,
    namespace: str,
    tape_index: int,
    decision_epoch: int,
) -> ShadowCeDecision:
    actions = action_vectors(protocol)
    scores = tuple(
        shadow.project_action(
            candidates,
            action,
            observation_tick=observation_tick,
            application_epoch=application_epoch,
            protocol=protocol,
            sample_count=sample_count,
            namespace=namespace,
            tape_index=tape_index,
            decision_epoch=decision_epoch,
        )
        for action in actions
    )
    selected = max(range(len(actions)), key=lambda index: scores[index].key(index))
    return ShadowCeDecision(selected, actions[selected], scores[selected], scores)


def _placements(
    candidates: Sequence[PublicCandidate], action: Sequence[str], protocol: Mapping[str, Any]
) -> tuple[dict, ...]:
    requests = tuple(
        Request(candidate.pool, candidate.deadline_tick, ordinal)
        for ordinal, candidate in enumerate(candidates)
    )
    return pack_requests(requests, action, protocol)


def _first_stage_successes(
    candidates: Sequence[PublicCandidate],
    action: Sequence[str],
    *,
    sample_quantile: float,
    decision_epoch: int,
    protocol: Mapping[str, Any],
    namespace: str,
    tape_index: int,
) -> tuple[tuple[PublicCandidate, dict], ...]:
    result = []
    for placement in _placements(candidates, action, protocol):
        candidate = candidates[int(placement["ordinal"])]
        probability = candidate.probability(str(placement["profile_id"]))
        draw = keyed_uniform(
            namespace,
            tape_index,
            "belief",
            int(decision_epoch),
            float(sample_quantile),
            candidate.candidate_id,
            int(candidate.attempt),
        )
        if draw < probability:
            result.append((candidate, placement))
    return tuple(result)


def _add_projected(
    service: CausalCqfService,
    candidate: PublicCandidate,
    placement: Mapping[str, Any],
    *,
    stage: int,
    application_epoch: int,
    protocol: Mapping[str, Any],
    adapter: Mapping[str, Any],
    payload_bytes: int,
) -> tuple[str, int]:
    pair_ends = protocol["resource_and_time_geometry"]["pair_end_ticks"]
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    tx_end = (
        int(application_epoch) * 30720
        + int(pair_ends[int(placement["pair_end_exclusive"]) - 1])
    )
    gateway_entry = (
        tx_end
        + int(processing["decode"])
        + int(processing["radio_to_gateway_forward"])
    )
    projected_id = f"h2s{stage}:{candidate.candidate_id}:a{candidate.attempt}"
    spec = BASE.MessageSpec(
        projected_id,
        candidate.pool,
        "event" if candidate.pool == "reported_event" else "periodic",
        int(candidate.generation_epoch) * 30720,
        int(candidate.deadline_tick),
        int(payload_bytes),
        int(candidate.hop_count),
    )
    service.add(spec, gateway_entry)
    return projected_id, int(candidate.deadline_tick)


def _stratified_public_draw(
    namespace: str,
    tape_index: int,
    decision_epoch: int,
    first_quantile: float,
    candidate: PublicCandidate,
    sample: int,
    sample_count: int,
) -> float:
    """One keyed random rotation plus an equal-width public sample grid."""

    rotation = keyed_uniform(
        namespace,
        tape_index,
        "shadow-h2-second-stratified-v1",
        int(decision_epoch),
        float(first_quantile),
        candidate.candidate_id,
        int(candidate.attempt),
    )
    return (rotation + (int(sample) + 0.5) / int(sample_count)) % 1.0


def sampled_two_action_value(
    shadow: VirtualGatewayShadow,
    first_candidates: Sequence[PublicCandidate],
    first_action: Sequence[str],
    second_candidates: Sequence[PublicCandidate],
    second_action: Sequence[str],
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
) -> float:
    """Evaluate a two-action sequence without double-counting first-stage delivery."""

    if second_sample_count < 1:
        raise ValueError("second_sample_count must be positive")
    base = shadow._rebuild(observation_tick)  # internal model state, never actual CQF telemetry
    snapshot = base.snapshot()
    existing_deadlines = {frame.message_id: frame.deadline_tick for frame in snapshot.frames}
    first_successes = _first_stage_successes(
        first_candidates,
        first_action,
        sample_quantile=first_quantile,
        decision_epoch=decision_epoch,
        protocol=protocol,
        namespace=namespace,
        tape_index=tape_index,
    )
    second_placements = _placements(second_candidates, second_action, protocol)
    values = []
    for sample in range(second_sample_count):
        service = CausalCqfService(adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]), snapshot)
        deadlines = dict(existing_deadlines)
        for candidate, placement in first_successes:
            message_id, deadline = _add_projected(
                service,
                candidate,
                placement,
                stage=1,
                application_epoch=first_application_epoch,
                protocol=protocol,
                adapter=adapter,
                payload_bytes=payload_bytes,
            )
            deadlines[message_id] = deadline
        for placement in second_placements:
            candidate = second_candidates[int(placement["ordinal"])]
            probability = candidate.probability(str(placement["profile_id"]))
            draw = _stratified_public_draw(
                namespace,
                tape_index,
                decision_epoch,
                first_quantile,
                candidate,
                sample,
                second_sample_count,
            )
            if draw >= probability:
                continue
            message_id, deadline = _add_projected(
                service,
                candidate,
                placement,
                stage=2,
                application_epoch=second_application_epoch,
                protocol=protocol,
                adapter=adapter,
                payload_bytes=payload_bytes,
            )
            deadlines[message_id] = deadline
        service.drain()
        values.append(float(sum(
            delivery <= deadlines[message_id]
            for message_id, delivery in service.deliveries.items()
        )))
    return sum(values) / len(values)


def _branch_second_values(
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
) -> tuple[float, ...]:
    """Reuse the exact common first-stage CQF prefix across second actions."""

    if second_sample_count < 1:
        raise ValueError("second_sample_count must be positive")
    base = shadow._rebuild(observation_tick)  # internal model state only
    first_service = CausalCqfService(
        adapter,
        int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]),
        base.snapshot(),
    )
    first_deadlines = {
        frame.message_id: frame.deadline_tick for frame in base.snapshot().frames
    }
    for candidate, placement in _first_stage_successes(
        first_candidates,
        first_action,
        sample_quantile=first_quantile,
        decision_epoch=decision_epoch,
        protocol=protocol,
        namespace=namespace,
        tape_index=tape_index,
    ):
        message_id, deadline = _add_projected(
            first_service,
            candidate,
            placement,
            stage=1,
            application_epoch=first_application_epoch,
            protocol=protocol,
            adapter=adapter,
            payload_bytes=payload_bytes,
        )
        first_deadlines[message_id] = deadline

    # No second-stage radio result can enter the gateway before the start of
    # its application epoch.  Advancing this common prefix is therefore
    # algebraically identical to adding future frames first and then draining.
    first_service.advance_to(int(second_application_epoch) * 30720)
    prefix_timely = sum(
        delivery <= first_deadlines[message_id]
        for message_id, delivery in first_service.deliveries.items()
    )
    prefix_snapshot = first_service.snapshot()
    pending_deadlines = {
        frame.message_id: frame.deadline_tick for frame in prefix_snapshot.frames
    }
    values = []
    for second_action in second_actions:
        placements = _placements(second_candidates, second_action, protocol)
        samples = []
        for sample in range(second_sample_count):
            service = CausalCqfService(
                adapter,
                int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]),
                prefix_snapshot,
            )
            deadlines = dict(pending_deadlines)
            for placement in placements:
                candidate = second_candidates[int(placement["ordinal"])]
                probability = candidate.probability(str(placement["profile_id"]))
                draw = _stratified_public_draw(
                    namespace,
                    tape_index,
                    decision_epoch,
                    first_quantile,
                    candidate,
                    sample,
                    second_sample_count,
                )
                if draw >= probability:
                    continue
                message_id, deadline = _add_projected(
                    service,
                    candidate,
                    placement,
                    stage=2,
                    application_epoch=second_application_epoch,
                    protocol=protocol,
                    adapter=adapter,
                    payload_bytes=payload_bytes,
                )
                deadlines[message_id] = deadline
            service.drain()
            samples.append(float(prefix_timely + sum(
                delivery <= deadlines[message_id]
                for message_id, delivery in service.deliveries.items()
            )))
        values.append(sum(samples) / len(samples))
    return tuple(values)


def _branch_task(arguments: tuple[Any, ...]) -> tuple[float, ...]:
    """Pickle-safe worker entry for an optional persistent process pool."""

    (
        shadow,
        first_candidates,
        first_action,
        second_candidates,
        second_actions,
        observation_tick,
        first_application_epoch,
        second_application_epoch,
        first_quantile,
        second_sample_count,
        protocol,
        adapter,
        payload_bytes,
        namespace,
        tape_index,
        decision_epoch,
    ) = arguments
    return _branch_second_values(
        shadow,
        first_candidates,
        first_action,
        second_candidates,
        second_actions,
        observation_tick=observation_tick,
        first_application_epoch=first_application_epoch,
        second_application_epoch=second_application_epoch,
        first_quantile=first_quantile,
        second_sample_count=second_sample_count,
        protocol=protocol,
        adapter=adapter,
        payload_bytes=payload_bytes,
        namespace=namespace,
        tape_index=tape_index,
        decision_epoch=decision_epoch,
    )


def select_shadow_h2(
    shadow: VirtualGatewayShadow,
    candidates: Sequence[PublicCandidate],
    *,
    observation_tick: int,
    decision_epoch: int,
    protocol: Mapping[str, Any],
    adapter: Mapping[str, Any],
    quantiles: Sequence[float],
    second_sample_count: int,
    future_periodic: Sequence[PublicCandidate],
    event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...],
    payload_bytes: int,
    namespace: str,
    tape_index: int,
    executor: Any | None = None,
) -> ShadowH2Decision:
    if not quantiles:
        raise ValueError("quantiles must not be empty")
    if second_sample_count < 1:
        raise ValueError("second_sample_count must be positive")
    actions = action_vectors(protocol)
    branches: list[tuple[int, tuple[Any, ...]]] = []
    for first_index, first_action in enumerate(actions):
        for quantile in quantiles:
            transitioned = _sample_transition(
                candidates,
                first_action,
                float(quantile),
                decision_epoch,
                protocol,
                namespace,
                tape_index,
                future_periodic,
                event_report_mean,
                future_event_probabilities,
            )
            branches.append((first_index, (
                shadow,
                tuple(candidates),
                tuple(first_action),
                tuple(transitioned),
                tuple(actions),
                int(observation_tick),
                int(decision_epoch + 1),
                int(decision_epoch + 2),
                float(quantile),
                int(second_sample_count),
                protocol,
                adapter,
                int(payload_bytes),
                str(namespace),
                int(tape_index),
                int(decision_epoch),
            )))
    branch_arguments = [arguments for _, arguments in branches]
    if executor is None:
        branch_results = [_branch_task(arguments) for arguments in branch_arguments]
    else:
        branch_results = list(executor.map(_branch_task, branch_arguments))
    sample_values_by_action: list[list[float]] = [[] for _ in actions]
    for (first_index, _), second_values in zip(branches, branch_results):
        sample_values_by_action[first_index].append(max(second_values))
    values = [sum(rows) / len(rows) for rows in sample_values_by_action]
    sequence_evaluations = len(branches) * len(actions)
    selected = max(range(len(actions)), key=lambda index: (values[index], -index))
    return ShadowH2Decision(
        selected,
        actions[selected],
        values[selected],
        tuple(values),
        sequence_evaluations,
        sequence_evaluations * second_sample_count,
    )

