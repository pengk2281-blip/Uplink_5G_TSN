"""Event-bucket, snapshot-sharing exact successor for shadow H2."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfSnapshot
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v2 import EventBucketCqfService
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
    _sample_transition,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    ShadowH2Decision,
    _add_projected,
    _first_stage_successes,
    _placements,
    _stratified_public_draw,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import _check_deadline
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


def _branch_second_values_from_snapshot(
    snapshot: CausalCqfSnapshot,
    phase_tick: int,
    first_candidates: Sequence[PublicCandidate],
    first_action: Sequence[str],
    second_candidates: Sequence[PublicCandidate],
    second_actions: Sequence[Sequence[str]],
    *,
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
    deadline_monotonic: float | None = None,
) -> tuple[float, ...]:
    if second_sample_count < 1:
        raise ValueError("second_sample_count must be positive")
    _check_deadline(deadline_monotonic)
    first_service = EventBucketCqfService(adapter, int(phase_tick), snapshot)
    first_deadlines = {frame.message_id: frame.deadline_tick for frame in snapshot.frames}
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
        _check_deadline(deadline_monotonic)
        placements = _placements(second_candidates, second_action, protocol)
        samples = []
        for sample in range(second_sample_count):
            _check_deadline(deadline_monotonic)
            service = EventBucketCqfService(adapter, int(phase_tick), prefix_snapshot)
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
    return _branch_second_values_from_snapshot(
        arguments[0], arguments[1], arguments[2], arguments[3], arguments[4], arguments[5],
        first_application_epoch=arguments[6],
        second_application_epoch=arguments[7],
        first_quantile=arguments[8],
        second_sample_count=arguments[9],
        protocol=arguments[10],
        adapter=arguments[11],
        payload_bytes=arguments[12],
        namespace=arguments[13],
        tape_index=arguments[14],
        decision_epoch=arguments[15],
        deadline_monotonic=arguments[16],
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
    deadline_monotonic: float | None = None,
) -> ShadowH2Decision:
    if not quantiles:
        raise ValueError("quantiles must not be empty")
    if second_sample_count < 1:
        raise ValueError("second_sample_count must be positive")
    _check_deadline(deadline_monotonic)
    actions = action_vectors(protocol)
    phase_tick = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])
    snapshot = shadow._rebuild(observation_tick).snapshot()
    _check_deadline(deadline_monotonic)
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
                snapshot,
                phase_tick,
                tuple(candidates),
                tuple(first_action),
                tuple(transitioned),
                tuple(actions),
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
                deadline_monotonic,
            )))
    branch_arguments = [arguments for _, arguments in branches]
    if executor is None:
        branch_results = [_branch_task(arguments) for arguments in branch_arguments]
    else:
        branch_results = list(executor.map(_branch_task, branch_arguments))
    _check_deadline(deadline_monotonic)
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
