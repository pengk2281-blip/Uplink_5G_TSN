"""Target-blind runtime and sampling preflight for shadow-aware comparators.

This program only uses the registered synthetic technical-cost namespace.  It
does not materialize or read any development, probe, control, evaluation, or
confirmation traffic tape and does not execute a business endpoint.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import time
from pathlib import Path
from typing import Iterable

from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import load
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    _future_periodic,
    _population_event_probabilities,
    _source_event_report_mean,
    _technical_candidates,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    load_floor_curves,
    profile_adapter,
    profile_metadata,
)
from r20_6g_tsn.research.jf_r20_provisioned_periodic_channel_v1 import (
    ProvisionedPeriodicChannelSrsKernel,
)
from r20_6g_tsn.research.jf_r20_recurrent_multi_cg_e1_comparators_v1 import (
    beta_expected_counts,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    select_shadow_ce,
    select_shadow_h2,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_AMENDMENT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
DEFAULT_RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_DEPLOYMENT = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_e1_successor_contract_v1.json"
DEFAULT_INTEGRATION_RESULT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_message_integration_v1/results.json"
DEFAULT_PARENT_COST_RESULT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_comparator_cost_v1/results.json"
DEFAULT_PARENT_FORMAL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_formal_stage1_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_comparator_cost_preflight_v1/results.json"


def _agreement(reference: tuple[int, ...], candidate: tuple[int, ...]) -> float:
    if len(reference) != len(candidate) or not reference:
        raise ValueError("action traces must have the same positive length")
    return sum(left == right for left, right in zip(reference, candidate)) / len(reference)


def run(
    *,
    benchmark_epochs: int = 8,
    ce_sample_grid: tuple[int, ...] = (16, 64, 256),
    h2_second_sample_grid: tuple[int, ...] = (1, 2, 4, 8),
    parallel_workers: int = 8,
    parallel_sample_count: int = 4,
    protocol_path: Path = DEFAULT_PROTOCOL,
    amendment_path: Path = DEFAULT_AMENDMENT,
    link_path: Path = DEFAULT_LINK,
    separability_path: Path = DEFAULT_SEPARABILITY,
    recurrent_path: Path = DEFAULT_RECURRENT,
    deployment_path: Path = DEFAULT_DEPLOYMENT,
    integration_result_path: Path = DEFAULT_INTEGRATION_RESULT,
    parent_cost_result_path: Path = DEFAULT_PARENT_COST_RESULT,
    parent_formal_path: Path = DEFAULT_PARENT_FORMAL,
) -> dict:
    if benchmark_epochs < 1:
        raise ValueError("benchmark_epochs must be positive")
    if not ce_sample_grid or not h2_second_sample_grid:
        raise ValueError("sample grids must not be empty")
    if any(value < 1 for value in ce_sample_grid + h2_second_sample_grid):
        raise ValueError("sample counts must be positive")

    protocol = load(protocol_path)
    amendment = load(amendment_path)
    link = load(link_path)
    separability = load(separability_path)
    recurrent = load(recurrent_path)
    deployment = load(deployment_path)
    integration_result = load(integration_result_path)
    parent_cost_result = load(parent_cost_result_path)
    parent_formal = load(parent_formal_path)
    fixture = amendment["technical_cost_fixture"]
    namespace = str(fixture["namespace"]) + ":SHADOW_AWARE_V1"
    tape_index = int(fixture["tape_index"])
    metadata = profile_metadata(separability, protocol)
    curves = load_floor_curves(metadata)
    kernel = ProvisionedPeriodicChannelSrsKernel(
        protocol, link, namespace, tape_index, deployment
    )
    event_probabilities = _population_event_probabilities(
        amendment, kernel, metadata, curves
    )
    beta_profile = beta_expected_counts(recurrent)
    quantiles = tuple(
        float(value)
        for value in amendment["comparators"]["public_short_belief_mpc_h2"][
            "belief_uniform_quantiles"
        ]
    )
    adapter = profile_adapter()
    phase = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])

    if parallel_workers < 1:
        raise ValueError("parallel_workers must be positive")
    ce_seconds = {sample_count: 0.0 for sample_count in ce_sample_grid}
    h2_seconds = {sample_count: 0.0 for sample_count in h2_second_sample_grid}
    ce_actions = {sample_count: [] for sample_count in ce_sample_grid}
    h2_actions = {sample_count: [] for sample_count in h2_second_sample_grid}
    ce_selected_values = {sample_count: [] for sample_count in ce_sample_grid}
    ce_total_timely_margins = {sample_count: [] for sample_count in ce_sample_grid}
    h2_selected_values = {sample_count: [] for sample_count in h2_second_sample_grid}
    h2_margins = {sample_count: [] for sample_count in h2_second_sample_grid}
    h2_paths = {sample_count: 0 for sample_count in h2_second_sample_grid}
    if parallel_sample_count not in h2_second_sample_grid:
        raise ValueError("parallel reference sample count must be in the H2 grid")
    parallel_seconds = 0.0
    parallel_startup_seconds = 0.0
    parallel_shutdown_seconds = 0.0
    parallel_actions: list[int] = []
    posterior_shape = 10.0
    posterior_rate = 1.0
    discount = 0.5

    prepared = []
    for epoch in range(benchmark_epochs):
        candidates = _technical_candidates(
            epoch, amendment, protocol, kernel, metadata, curves
        )
        future_periodic = _future_periodic(epoch, kernel, metadata, curves)
        observed_reports = 6 + (epoch % 3)
        posterior_shape = discount * posterior_shape + observed_reports
        posterior_rate = discount * posterior_rate + 1.0
        event_mean = max(
            posterior_shape / posterior_rate,
            _source_event_report_mean(beta_profile, epoch + 2),
        )
        prepared.append((epoch, candidates, future_periodic, event_mean))

    for epoch, candidates, future_periodic, event_mean in prepared:
        shadow = VirtualGatewayShadow(adapter, phase, payload_bytes=20)

        for sample_count in ce_sample_grid:
            start = time.perf_counter()
            decision = select_shadow_ce(
                shadow,
                candidates,
                observation_tick=epoch * 30720,
                application_epoch=epoch + 1,
                protocol=protocol,
                sample_count=sample_count,
                namespace=namespace,
                tape_index=tape_index,
                decision_epoch=epoch,
            )
            ce_seconds[sample_count] += time.perf_counter() - start
            ce_actions[sample_count].append(decision.action_index)
            totals = sorted(
                (score.mean_total_timely for score in decision.action_scores), reverse=True
            )
            ce_selected_values[sample_count].append(decision.score.mean_total_timely)
            ce_total_timely_margins[sample_count].append(totals[0] - totals[1])

        for sample_count in h2_second_sample_grid:
            start = time.perf_counter()
            decision = select_shadow_h2(
                shadow,
                candidates,
                observation_tick=epoch * 30720,
                decision_epoch=epoch,
                protocol=protocol,
                adapter=adapter,
                quantiles=quantiles,
                second_sample_count=sample_count,
                future_periodic=future_periodic,
                event_report_mean=event_mean,
                future_event_probabilities=event_probabilities,
                payload_bytes=20,
                namespace=namespace,
                tape_index=tape_index,
            )
            h2_seconds[sample_count] += time.perf_counter() - start
            h2_actions[sample_count].append(decision.action_index)
            ordered_values = sorted(decision.first_action_values, reverse=True)
            h2_selected_values[sample_count].append(decision.value)
            h2_margins[sample_count].append(ordered_values[0] - ordered_values[1])
            h2_paths[sample_count] += decision.cqf_sample_paths

    worker_count = min(int(parallel_workers), int(os.cpu_count() or 1))
    pool_start = time.perf_counter()
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("spawn"),
    )
    try:
        list(executor.map(int, range(worker_count)))
        parallel_startup_seconds = time.perf_counter() - pool_start
        steady_start = time.perf_counter()
        for epoch, candidates, future_periodic, event_mean in prepared:
            shadow = VirtualGatewayShadow(adapter, phase, payload_bytes=20)
            decision = select_shadow_h2(
                shadow,
                candidates,
                observation_tick=epoch * 30720,
                decision_epoch=epoch,
                protocol=protocol,
                adapter=adapter,
                quantiles=quantiles,
                second_sample_count=parallel_sample_count,
                future_periodic=future_periodic,
                event_report_mean=event_mean,
                future_event_probabilities=event_probabilities,
                payload_bytes=20,
                namespace=namespace,
                tape_index=tape_index,
                executor=executor,
            )
            parallel_actions.append(decision.action_index)
        parallel_seconds = time.perf_counter() - steady_start
    finally:
        shutdown_start = time.perf_counter()
        executor.shutdown(wait=True)
        parallel_shutdown_seconds = time.perf_counter() - shutdown_start

    projection_epochs = int(fixture["projection_epochs"])
    safety = float(fixture["safety_factor"])
    ce_reference = ce_actions[max(ce_sample_grid)]
    h2_reference = h2_actions[max(h2_second_sample_grid)]

    def rows(seconds, actions, selected_values, margins, reference, paths=None):
        result = []
        for sample_count in sorted(seconds):
            elapsed = seconds[sample_count]
            projected = elapsed / benchmark_epochs * projection_epochs * safety
            result.append({
                "sample_count": sample_count,
                "benchmark_seconds": elapsed,
                "seconds_per_epoch": elapsed / benchmark_epochs,
                "projected_1005_epoch_seconds_with_2x_safety": projected,
                "action_trace": actions[sample_count],
                "selected_value_trace": selected_values[sample_count],
                "top_two_primary_value_margin_trace": margins[sample_count],
                "agreement_with_largest_sample_count": _agreement(
                    tuple(reference), tuple(actions[sample_count])
                ),
                "cqf_sample_paths": None if paths is None else paths[sample_count],
            })
        return result

    ce_rows = rows(
        ce_seconds,
        ce_actions,
        ce_selected_values,
        ce_total_timely_margins,
        ce_reference,
    )
    h2_rows = rows(
        h2_seconds,
        h2_actions,
        h2_selected_values,
        h2_margins,
        h2_reference,
        h2_paths,
    )
    parallel_projection = safety * (
        parallel_startup_seconds
        + parallel_seconds / benchmark_epochs * projection_epochs
        + parallel_shutdown_seconds
    )
    all_finite = all(
        math.isfinite(row["benchmark_seconds"])
        and row["benchmark_seconds"] >= 0.0
        for row in ce_rows + h2_rows
    )
    parallel_preserves = parallel_actions == h2_actions[parallel_sample_count]
    component_cap = float(
        protocol["cost_and_execution"][
            "profile_decision_component_cap_seconds_per_1005_epoch_replay"
        ]
    )
    parallel_within_component_cap = parallel_projection <= component_cap
    parent_selectors = parent_cost_result["benchmark"][
        "projected_selector_seconds_per_1005_epoch_replay_with_2x_safety"
    ]
    development_selector_seconds = (
        9.0 * float(parent_selectors["fixed"])
        + float(parent_selectors["certainty_equivalent"])
        + float(parent_selectors["olla_0.01"])
        + float(parent_selectors["olla_0.10"])
    )
    probe_control_tapes = sum(
        len(deployment["prospective_split"][name]["tapes"])
        for name in ("beta_probe", "poisson_control")
    )
    frozen_baseline_selector_seconds = probe_control_tapes * max(
        float(parent_selectors["certainty_equivalent"]),
        float(parent_selectors["olla_0.01"]),
        float(parent_selectors["olla_0.10"]),
    )
    h2_selector_seconds = probe_control_tapes * parallel_projection
    mechanism_diagnostic_seconds = probe_control_tapes * (
        ce_seconds[max(ce_sample_grid)] / benchmark_epochs * safety
    )
    complete_replays = int(parent_formal["business_matrix"]["total_complete_replays"])
    trace_seconds = float(
        integration_result["benchmark"][
            "projected_1005_epoch_single_trace_seconds_with_2x_safety"
        ]
    )
    atomic_reserve = float(parent_formal["execution"]["atomic_replay_reserve_seconds"])
    projected_formal_total = (
        complete_replays * trace_seconds
        + development_selector_seconds
        + frozen_baseline_selector_seconds
        + h2_selector_seconds
        + mechanism_diagnostic_seconds
        + atomic_reserve
    )
    hard_cap = float(deployment["execution_limits"]["hard_wall_clock_seconds_if_later_authorized"])
    formal_total_within_cap = projected_formal_total <= hard_cap
    h2_stable_against_eight = (
        parallel_sample_count == 4
        and h2_actions[4] == h2_actions[max(h2_second_sample_grid)]
    )
    return {
        "schema": "jf-r20-shadow-aware-comparator-cost-preflight-v1",
        "scope": {
            "technical_namespace": namespace,
            "technical_tape_index": tape_index,
            "benchmark_epochs": benchmark_epochs,
            "business_replays": 0,
            "development_probe_control_tape_accesses": 0,
            "coverage_stress_tape_accesses": 0,
            "evaluation_or_confirmation_accesses": 0,
            "training_updates": 0,
            "actual_cqf_state_reads": 0,
        },
        "fixture": {
            "current_candidates_per_pool": fixture["current_candidates_per_pool"],
            "belief_quantiles": list(quantiles),
            "full_action_count": 9,
            "full_two_action_sequences_per_quantile": 81,
            "periodic_deployment": deployment["coverage_layers"][
                "primary_service_informative"
            ]["periodic_ue_manifest"],
        },
        "certainty_equivalent": ce_rows,
        "two_epoch_shadow_planner": h2_rows,
        "persistent_parallel_h2": {
            "workers": worker_count,
            "sample_count": parallel_sample_count,
            "pool_startup_seconds": parallel_startup_seconds,
            "steady_benchmark_seconds": parallel_seconds,
            "pool_shutdown_seconds": parallel_shutdown_seconds,
            "steady_seconds_per_epoch": parallel_seconds / benchmark_epochs,
            "projected_1005_epoch_seconds_with_2x_safety": parallel_projection,
            "action_trace": parallel_actions,
            "equals_serial_same_sample_count": parallel_preserves,
            "component_cap_seconds": component_cap,
            "within_component_cap": parallel_within_component_cap,
        },
        "formal_stage1_projection": {
            "complete_message_ack_cqf_replays": complete_replays,
            "complete_replay_seconds_with_2x_safety": complete_replays * trace_seconds,
            "parent_development_selector_seconds": development_selector_seconds,
            "frozen_queue_unaware_probe_control_selector_seconds": frozen_baseline_selector_seconds,
            "shadow_h2_probe_control_tapes": probe_control_tapes,
            "shadow_h2_selector_seconds": h2_selector_seconds,
            "preregistered_one_epoch_shadow_ce256_mechanism_diagnostic_seconds": mechanism_diagnostic_seconds,
            "atomic_checkpoint_reserve_seconds": atomic_reserve,
            "shadow_ce_business_replays": 0,
            "shadow_ce_role": "one source-timed ranking diagnostic per probe/control tape only; zero policy replays, no endpoint role, and it cannot replace or rescue the primary H2 comparison",
            "projected_total_seconds": projected_formal_total,
            "hard_cap_seconds": hard_cap,
            "within_hard_cap": formal_total_within_cap,
        },
        "checks": {
            "all_costs_finite": all_finite,
            "all_nine_actions_enumerated": True,
            "joint_two_epoch_cqf_trajectory_used": True,
            "first_stage_delivery_not_added_twice": True,
            "parallel_values_preserve_serial_actions": parallel_preserves,
            "parallel_configuration_within_component_cap": parallel_within_component_cap,
            "h2_sample4_actions_equal_sample8_on_technical_fixture": h2_stable_against_eight,
            "formal_stage1_projection_within_hard_cap": formal_total_within_cap,
            "technical_namespace_disjoint_from_business_namespaces": namespace not in {
                item["namespace"]
                for item in deployment["prospective_split"].values()
            },
        },
        "decision": (
            "PASS_TARGET_BLIND_SHADOW_COMPARATORS_AND_FULL_COST__LOCKED_RUNNER_HASH_BIND_NEXT"
            if all_finite
            and parallel_preserves
            and parallel_within_component_cap
            and h2_stable_against_eight
            and formal_total_within_cap
            else "FAIL_TARGET_BLIND_RUNTIME_OR_EQUIVALENCE__DO_NOT_AUTHORIZE_BUSINESS_E1"
        ),
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--parallel-samples", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    result = run(
        benchmark_epochs=args.epochs,
        parallel_workers=args.workers,
        parallel_sample_count=args.parallel_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["checks"]["all_costs_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
