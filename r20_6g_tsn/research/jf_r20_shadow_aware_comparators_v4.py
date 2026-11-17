"""Exact serial-optimized H2 with cached public draws and projections."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfSnapshot
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v2 import (
    EventBucketCqfService as CausalCqfService,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
    _sample_transition,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    ShadowH2Decision,
    _first_stage_successes,
    _placements,
    _stratified_public_draw,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import _check_deadline
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


def _addition(candidate, placement, stage, application_epoch, protocol, adapter, payload_bytes):
    pair_ends = protocol["resource_and_time_geometry"]["pair_end_ticks"]
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    tx_end = int(application_epoch) * 30720 + int(
        pair_ends[int(placement["pair_end_exclusive"]) - 1]
    )
    gateway_entry = tx_end + int(processing["decode"]) + int(
        processing["radio_to_gateway_forward"]
    )
    message_id = f"h2s{stage}:{candidate.candidate_id}:a{candidate.attempt}"
    spec = BASE.MessageSpec(
        message_id,
        candidate.pool,
        "event" if candidate.pool == "reported_event" else "periodic",
        int(candidate.generation_epoch) * 30720,
        int(candidate.deadline_tick),
        int(payload_bytes),
        int(candidate.hop_count),
    )
    return spec, gateway_entry, int(candidate.deadline_tick)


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
    _check_deadline(deadline_monotonic)
    first_service = CausalCqfService(adapter, int(phase_tick), snapshot)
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
        spec, entry, deadline = _addition(
            candidate, placement, 1, first_application_epoch,
            protocol, adapter, payload_bytes,
        )
        first_service.add(spec, entry)
        first_deadlines[spec.message_id] = deadline
    first_service.advance_to(int(second_application_epoch) * 30720)
    prefix_timely = sum(
        delivery <= first_deadlines[message_id]
        for message_id, delivery in first_service.deliveries.items()
    )
    prefix_snapshot = first_service.snapshot()
    pending_deadlines = {
        frame.message_id: frame.deadline_tick for frame in prefix_snapshot.frames
    }
    placements_by_action = tuple(
        _placements(second_candidates, action, protocol) for action in second_actions
    )
    prepared_by_action = tuple(tuple(
        (
            second_candidates[int(placement["ordinal"])],
            placement,
            _addition(
                second_candidates[int(placement["ordinal"])], placement, 2,
                second_application_epoch, protocol, adapter, payload_bytes,
            ),
        )
        for placement in placements
    ) for placements in placements_by_action)
    draws = {
        (candidate.candidate_id, int(candidate.attempt), sample): _stratified_public_draw(
            namespace,
            tape_index,
            decision_epoch,
            first_quantile,
            candidate,
            sample,
            second_sample_count,
        )
        for candidate in second_candidates
        for sample in range(second_sample_count)
    }
    scenario_values: dict[tuple, float] = {}
    values = []
    for prepared in prepared_by_action:
        _check_deadline(deadline_monotonic)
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
                service = CausalCqfService(adapter, int(phase_tick), prefix_snapshot)
                deadlines = dict(pending_deadlines)
                for spec, entry, deadline in additions:
                    service.add(spec, entry)
                    deadlines[spec.message_id] = deadline
                service.drain()
                cached = float(prefix_timely + sum(
                    delivery <= deadlines[message_id]
                    for message_id, delivery in service.deliveries.items()
                ))
                scenario_values[signature] = cached
            samples.append(cached)
        values.append(sum(samples) / len(samples))
    return tuple(values)


def _branch_task(arguments: tuple[Any, ...]) -> tuple[float, ...]:
    return _branch_second_values_from_snapshot(
        arguments[0], arguments[1], arguments[2], arguments[3], arguments[4], arguments[5],
        first_application_epoch=arguments[6], second_application_epoch=arguments[7],
        first_quantile=arguments[8], second_sample_count=arguments[9],
        protocol=arguments[10], adapter=arguments[11], payload_bytes=arguments[12],
        namespace=arguments[13], tape_index=arguments[14], decision_epoch=arguments[15],
        deadline_monotonic=arguments[16],
    )


def select_shadow_h2(
    shadow: VirtualGatewayShadow,
    candidates: Sequence[PublicCandidate],
    *, observation_tick: int, decision_epoch: int, protocol: Mapping[str, Any],
    adapter: Mapping[str, Any], quantiles: Sequence[float], second_sample_count: int,
    future_periodic: Sequence[PublicCandidate], event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...], payload_bytes: int,
    namespace: str, tape_index: int, executor: Any | None = None,
    deadline_monotonic: float | None = None,
) -> ShadowH2Decision:
    if not quantiles or second_sample_count < 1:
        raise ValueError("quantiles and positive second_sample_count are required")
    _check_deadline(deadline_monotonic)
    actions = action_vectors(protocol)
    phase_tick = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])
    snapshot = shadow._rebuild(observation_tick).snapshot()
    branches = []
    for first_index, first_action in enumerate(actions):
        for quantile in quantiles:
            transitioned = _sample_transition(
                candidates, first_action, float(quantile), decision_epoch, protocol,
                namespace, tape_index, future_periodic, event_report_mean,
                future_event_probabilities,
            )
            branches.append((first_index, (
                snapshot, phase_tick, tuple(candidates), tuple(first_action),
                tuple(transitioned), tuple(actions), decision_epoch + 1,
                decision_epoch + 2, float(quantile), int(second_sample_count),
                protocol, adapter, int(payload_bytes), str(namespace), int(tape_index),
                int(decision_epoch), deadline_monotonic,
            )))
    arguments = [row[1] for row in branches]
    # The Windows process-pool path is slower for these fine-grained branches;
    # callers may still supply an executor for equivalence diagnostics.
    branch_results = (
        [_branch_task(row) for row in arguments]
        if executor is None else list(executor.map(_branch_task, arguments))
    )
    sample_values_by_action = [[] for _ in actions]
    for (first_index, _), second_values in zip(branches, branch_results):
        sample_values_by_action[first_index].append(max(second_values))
    values = [sum(rows) / len(rows) for rows in sample_values_by_action]
    selected = max(range(len(actions)), key=lambda index: (values[index], -index))
    sequences = len(branches) * len(actions)
    return ShadowH2Decision(
        selected, actions[selected], values[selected], tuple(values), sequences,
        sequences * second_sample_count,
    )
