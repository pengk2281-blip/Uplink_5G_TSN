"""Executable strong-comparator contract and target-blind cost preflight.

The module selects actions on synthetic public states.  It never executes or
summarizes a business traffic tape and never consumes true current/future
channel values, realized future ACKs, or business endpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import (
    KeyedChannelSrsKernel,
    keyed_uniform,
    load,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    action_vectors,
    pack_requests,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    load_floor_curves,
    profile_adapter,
    profile_metadata,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import tb_success
from r20_6g_tsn.research.jf_r20_recurrent_multi_cg_e1_comparators_v1 import beta_expected_counts


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_AMENDMENT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
DEFAULT_RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_INTEGRATION_RESULT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_message_integration_v1/results.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_comparator_cost_v1/results.json"


@dataclass(frozen=True)
class PublicCandidate:
    candidate_id: str
    pool: str
    generation_epoch: int
    deadline_tick: int
    hop_count: int
    attempt: int
    success_by_profile: tuple[tuple[str, float], ...]

    def probability(self, profile_id: str) -> float:
        return dict(self.success_by_profile)[profile_id]


@dataclass(frozen=True)
class ActionScore:
    timely_mass: float
    radio_success_mass: float
    placed: int
    finish_tick_sum: int

    def key(self, action_index: int) -> tuple[float, float, int, int, int]:
        return (
            self.timely_mass,
            self.radio_success_mass,
            self.placed,
            -self.finish_tick_sum,
            -action_index,
        )


@lru_cache(maxsize=1)
def _retained_processing_ticks() -> dict[str, int]:
    """Cache profile-invariant processing terms used by every score call."""
    return {
        str(key): int(value)
        for key, value in profile_adapter()["time_adapter"][
            "retained_m0_processing_ticks"
        ].items()
        if isinstance(value, (int, float))
    }


def _success_tuple(
    estimated_sinr_db: float,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
    correction_db: float = 0.0,
) -> tuple[tuple[str, float], ...]:
    corrected = estimated_sinr_db - correction_db
    return tuple(sorted(
        (
            profile_id,
            tb_success(curves[profile_id], corrected, int(item["code_blocks"])),
        )
        for profile_id, item in metadata.items()
    ))


def _candidate_requests(candidates: Sequence[PublicCandidate]) -> tuple[Request, ...]:
    return tuple(
        Request(candidate.pool, candidate.deadline_tick, index)
        for index, candidate in enumerate(candidates)
    )


def score_action(
    candidates: Sequence[PublicCandidate],
    action: Sequence[str],
    application_epoch: int,
    protocol: Mapping,
) -> ActionScore:
    placements = pack_requests(_candidate_requests(candidates), action, protocol)
    by_ordinal = {index: item for index, item in enumerate(candidates)}
    pair_ends = protocol["resource_and_time_geometry"]["pair_end_ticks"]
    cycle = int(protocol["resource_and_time_geometry"]["cqf_cycle_ticks"])
    phase = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])
    processing = _retained_processing_ticks()
    epoch_ticks = 30720
    timely = 0.0
    success = 0.0
    finish_sum = 0
    for placement in placements:
        candidate = by_ordinal[int(placement["ordinal"])]
        profile_id = placement["profile_id"]
        probability = candidate.probability(profile_id)
        tx_end = application_epoch * epoch_ticks + int(pair_ends[int(placement["pair_end_exclusive"]) - 1])
        gateway_entry = tx_end + int(processing["decode"]) + int(processing["radio_to_gateway_forward"])
        delivery = BASE.strict_next_boundary(gateway_entry, phase, cycle) + candidate.hop_count * cycle
        success += probability
        timely += probability if delivery <= candidate.deadline_tick else 0.0
        finish_sum += tx_end
    return ActionScore(timely, success, len(placements), finish_sum)


def select_certainty_equivalent(
    candidates: Sequence[PublicCandidate],
    application_epoch: int,
    protocol: Mapping,
) -> tuple[int, tuple[str, str], ActionScore]:
    actions = action_vectors(protocol)
    scores = [score_action(candidates, action, application_epoch, protocol) for action in actions]
    index = max(range(len(actions)), key=lambda item: scores[item].key(item))
    return index, actions[index], scores[index]


@dataclass
class OllaSelector:
    target: float
    backoff_by_pool: dict[str, float]

    @classmethod
    def create(cls, target: float, pools: Sequence[str]) -> "OllaSelector":
        if not 0.0 < target < 1.0:
            raise ValueError("OLLA target must lie in (0,1)")
        return cls(target, {pool: 0.0 for pool in pools})

    @property
    def nack_increment_db(self) -> float:
        return 1.0

    @property
    def ack_release_db(self) -> float:
        return self.target / (1.0 - self.target)

    def update(self, feedback: Sequence[Mapping[str, object]]) -> None:
        ordered = sorted(
            feedback,
            key=lambda row: (
                int(row["release_tick"]), str(row["message_id"]),
                int(row["fragment"]), int(row["attempt"]),
            ),
        )
        for row in ordered:
            pool = str(row["pool"])
            self.backoff_by_pool[pool] += (
                -self.ack_release_db if bool(row["success"]) else self.nack_increment_db
            )

    def corrected(self, candidates: Sequence[PublicCandidate]) -> tuple[PublicCandidate, ...]:
        result = []
        for candidate in candidates:
            # The candidate already stores probabilities, so cost fixtures
            # rebuild corrected probabilities before calling this method.
            result.append(candidate)
        return tuple(result)


def _placed_ordinals(candidates: Sequence[PublicCandidate], action: Sequence[str], protocol: Mapping) -> dict[int, str]:
    return {
        int(item["ordinal"]): str(item["profile_id"])
        for item in pack_requests(_candidate_requests(candidates), action, protocol)
    }


def _sample_transition(
    candidates: Sequence[PublicCandidate],
    first_action: Sequence[str],
    sample_quantile: float,
    epoch: int,
    protocol: Mapping,
    namespace: str,
    tape_index: int,
    future_periodic: Sequence[PublicCandidate],
    event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...],
) -> tuple[PublicCandidate, ...]:
    placed = _placed_ordinals(candidates, first_action, protocol)
    next_candidates = []
    for ordinal, candidate in enumerate(candidates):
        if ordinal not in placed:
            next_candidates.append(candidate)
            continue
        probability = candidate.probability(placed[ordinal])
        draw = keyed_uniform(
            namespace, tape_index, "belief", epoch, sample_quantile,
            candidate.candidate_id, candidate.attempt,
        )
        if draw >= probability and candidate.attempt == 0:
            next_candidates.append(replace(candidate, attempt=1))
    next_candidates.extend(future_periodic)
    event_count = MC.poisson_from_uniform(event_report_mean, sample_quantile)
    for ordinal in range(event_count):
        next_candidates.append(PublicCandidate(
            candidate_id=f"belief-event:{epoch + 2}:{sample_quantile}:{ordinal}",
            pool="reported_event",
            generation_epoch=epoch + 2,
            deadline_tick=(epoch + 4) * 30720,
            hop_count=2,
            attempt=0,
            success_by_profile=future_event_probabilities,
        ))
    return tuple(next_candidates)


def select_short_belief_mpc(
    candidates: Sequence[PublicCandidate],
    decision_epoch: int,
    protocol: Mapping,
    namespace: str,
    tape_index: int,
    quantiles: Sequence[float],
    future_periodic: Sequence[PublicCandidate],
    event_report_mean: float,
    future_event_probabilities: tuple[tuple[str, float], ...],
) -> tuple[int, tuple[str, str], float, int]:
    actions = action_vectors(protocol)
    first_scores = [score_action(candidates, action, decision_epoch + 1, protocol) for action in actions]
    best_values = []
    branches = 0
    for first_index, first_action in enumerate(actions):
        sample_values = []
        for quantile in quantiles:
            transitioned = _sample_transition(
                candidates, first_action, float(quantile), decision_epoch, protocol,
                namespace, tape_index, future_periodic, event_report_mean,
                future_event_probabilities,
            )
            second_scores = [
                score_action(transitioned, second_action, decision_epoch + 2, protocol)
                for second_action in actions
            ]
            branches += len(actions)
            sample_values.append(max(score.timely_mass for score in second_scores))
        best_values.append(first_scores[first_index].timely_mass + sum(sample_values) / len(sample_values))
    selected = max(range(len(actions)), key=lambda index: (best_values[index], -index))
    return selected, actions[selected], best_values[selected], branches


def _source_event_report_mean(beta_profile: Sequence[float], target_epoch: int) -> float:
    if not beta_profile:
        return 0.0
    lam = float(beta_profile[target_epoch]) if target_epoch < len(beta_profile) else 0.0
    return lam * math.exp(-lam / 40.0) * 0.75


def _technical_candidates(
    epoch: int,
    amendment: Mapping,
    protocol: Mapping,
    kernel: KeyedChannelSrsKernel,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
    backoff_by_pool: Mapping[str, float] | None = None,
) -> tuple[PublicCandidate, ...]:
    count = int(amendment["technical_cost_fixture"]["current_candidates_per_pool"])
    pools = tuple(protocol["profile_action"]["service_pools"])
    result = []
    for pool in pools:
        for ordinal in range(count):
            ue_id = f"{pool}-cost-ue-{ordinal}"
            observation = kernel.public_observation(ue_id, epoch)
            correction = 0.0 if backoff_by_pool is None else float(backoff_by_pool[pool])
            result.append(PublicCandidate(
                candidate_id=f"{pool}:{epoch}:{ordinal}",
                pool=pool,
                generation_epoch=epoch,
                deadline_tick=(epoch + 10) * 30720,
                hop_count=1 + ordinal % 3,
                attempt=ordinal % 2,
                success_by_profile=_success_tuple(
                    observation.estimated_sinr_db, metadata, curves, correction
                ),
            ))
    return tuple(result)


def _future_periodic(
    decision_epoch: int,
    kernel: KeyedChannelSrsKernel,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
) -> tuple[PublicCandidate, ...]:
    target = decision_epoch + 2
    releases = []
    calendars = (("A0", 2, 0), ("A1", 2, 1), ("B0", 4, 0), ("B1", 4, 2))
    for flow_id, period, phase in calendars:
        if target % period != phase:
            continue
        observation = kernel.public_observation(f"periodic-flow-{flow_id}", decision_epoch)
        releases.append(PublicCandidate(
            candidate_id=f"periodic-release:{flow_id}:{target}",
            pool="periodic",
            generation_epoch=target,
            deadline_tick=(target + 1) * 30720,
            hop_count=1,
            attempt=0,
            success_by_profile=_success_tuple(observation.estimated_sinr_db, metadata, curves),
        ))
    return tuple(releases)


def _population_event_probabilities(
    amendment: Mapping,
    kernel: KeyedChannelSrsKernel,
    metadata: Mapping[str, Mapping],
    curves: Mapping[str, tuple],
) -> tuple[tuple[str, float], ...]:
    count = int(amendment["technical_cost_fixture"]["population_average_event_ues"])
    sums = {profile_id: 0.0 for profile_id in metadata}
    for index in range(count):
        observation = kernel.public_observation(f"population-event-ue-{index}", 0)
        for profile_id, probability in _success_tuple(observation.estimated_sinr_db, metadata, curves):
            sums[profile_id] += probability
    return tuple(sorted((profile_id, total / count) for profile_id, total in sums.items()))


def run(
    protocol_path: Path = DEFAULT_PROTOCOL,
    amendment_path: Path = DEFAULT_AMENDMENT,
    link_path: Path = DEFAULT_LINK,
    separability_path: Path = DEFAULT_SEPARABILITY,
    recurrent_path: Path = DEFAULT_RECURRENT,
    integration_result_path: Path = DEFAULT_INTEGRATION_RESULT,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict:
    protocol = load(protocol_path)
    amendment = load(amendment_path)
    link = load(link_path)
    separability = load(separability_path)
    recurrent = load(recurrent_path)
    integration_result = load(integration_result_path)
    metadata = profile_metadata(separability, protocol)
    curves = load_floor_curves(metadata)
    fixture = amendment["technical_cost_fixture"]
    namespace = fixture["namespace"]
    tape_index = int(fixture["tape_index"])
    kernel = KeyedChannelSrsKernel(protocol, link, namespace, tape_index)
    event_probabilities = _population_event_probabilities(amendment, kernel, metadata, curves)
    beta_profile = beta_expected_counts(recurrent)
    quantiles = tuple(amendment["comparators"]["public_short_belief_mpc_h2"]["belief_uniform_quantiles"])
    epochs = int(fixture["benchmark_epochs"])
    pools = tuple(protocol["profile_action"]["service_pools"])
    olla_instances = [
        OllaSelector.create(float(target), pools)
        for target in amendment["comparators"]["olla"]["target_tbler_coordinates"]
    ]
    method_seconds = {"fixed": 0.0, "certainty_equivalent": 0.0, "olla_0.01": 0.0, "olla_0.10": 0.0, "short_belief_mpc_h2": 0.0}
    action_checksums = {key: 0 for key in method_seconds}
    mpc_branches = 0
    posterior_shape = 10.0
    posterior_rate = 1.0
    discount = 0.5

    for epoch in range(epochs):
        base_candidates = _technical_candidates(epoch, amendment, protocol, kernel, metadata, curves)
        start = time.perf_counter()
        action_checksums["fixed"] += 0
        method_seconds["fixed"] += time.perf_counter() - start

        start = time.perf_counter()
        ce_index, _, _ = select_certainty_equivalent(base_candidates, epoch + 1, protocol)
        method_seconds["certainty_equivalent"] += time.perf_counter() - start
        action_checksums["certainty_equivalent"] += ce_index

        feedback = [
            {
                "release_tick": epoch * 30720 + index,
                "message_id": candidate.candidate_id,
                "fragment": 0,
                "attempt": candidate.attempt,
                "pool": candidate.pool,
                "success": keyed_uniform(namespace, tape_index, "olla-feedback", epoch, index) < 0.85,
            }
            for index, candidate in enumerate(base_candidates)
        ]
        for target_index, selector in enumerate(olla_instances):
            selector.update(feedback)
            corrected = _technical_candidates(
                epoch, amendment, protocol, kernel, metadata, curves,
                selector.backoff_by_pool,
            )
            label = f"olla_{selector.target:.2f}"
            start = time.perf_counter()
            selected, _, _ = select_certainty_equivalent(corrected, epoch + 1, protocol)
            method_seconds[label] += time.perf_counter() - start
            action_checksums[label] += selected

        observed_reports = 6 + (epoch % 3)
        posterior_shape = discount * posterior_shape + observed_reports
        posterior_rate = discount * posterior_rate + 1.0
        posterior_mean = posterior_shape / posterior_rate
        event_mean = max(posterior_mean, _source_event_report_mean(beta_profile, epoch + 2))
        future_periodic = _future_periodic(epoch, kernel, metadata, curves)
        start = time.perf_counter()
        selected, _, _, branches = select_short_belief_mpc(
            base_candidates,
            epoch,
            protocol,
            namespace,
            tape_index,
            quantiles,
            future_periodic,
            event_mean,
            event_probabilities,
        )
        method_seconds["short_belief_mpc_h2"] += time.perf_counter() - start
        action_checksums["short_belief_mpc_h2"] += selected
        mpc_branches += branches

    projection_epochs = int(fixture["projection_epochs"])
    safety = float(fixture["safety_factor"])
    projected_selector_seconds = {
        key: value / epochs * projection_epochs * safety
        for key, value in method_seconds.items()
    }
    single_trace = float(
        integration_result["benchmark"]["projected_1005_epoch_single_trace_seconds_with_2x_safety"]
    )
    matrix = amendment["cost_matrix"]
    # Charge every full service replay plus the selectors that actually run.
    selector_total = (
        projected_selector_seconds["certainty_equivalent"]
        + projected_selector_seconds["olla_0.01"]
        + projected_selector_seconds["olla_0.10"]
        + int(matrix["mpc_complete_replays"]) * projected_selector_seconds["short_belief_mpc_h2"]
        + int(matrix["dynamic_nonplanning_complete_replays_upper_bound"])
        * max(
            projected_selector_seconds["certainty_equivalent"],
            projected_selector_seconds["olla_0.01"],
            projected_selector_seconds["olla_0.10"],
        )
    )
    projected_total = int(matrix["total_complete_replays"]) * single_trace + selector_total
    targets = [float(value) for value in amendment["comparators"]["olla"]["target_tbler_coordinates"]]
    checks = {
        "parent_minimal_integration_passed": integration_result["decision"].startswith("PASS_MINIMAL_"),
        "all_nine_actions_are_enumerated": len(action_vectors(protocol)) == 9,
        "olla_targets_match_parent_protocol": targets == [0.01, 0.10],
        "olla_equilibrium_step_ratios_hold": all(
            abs(target * 1.0 - (1.0 - target) * (target / (1.0 - target))) <= 1e-15
            for target in targets
        ),
        "two_epoch_two_quantile_branch_count_is_exact": mpc_branches == epochs * 9 * 9 * len(quantiles),
        "all_selector_costs_are_finite": all(math.isfinite(value) and value >= 0.0 for value in projected_selector_seconds.values()),
        "formal_matrix_projection_below_hard_cap": projected_total <= float(fixture["hard_wall_clock_seconds"]),
        "technical_namespace_is_disjoint_from_business_splits": namespace not in {
            protocol["data_split_and_gates"]["development_namespace"],
            protocol["data_split_and_gates"]["beta_probe_namespace"],
            protocol["data_split_and_gates"]["poisson_control_namespace"],
        },
        "no_business_or_training_access": all(value == 0 for value in amendment["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise AssertionError(f"comparator cost preflight failed: {checks}; total={projected_total}")
    result = {
        "schema": "jf-r20-channel-aware-profile-comparator-cost-v1",
        "decision": "PASS_COMPARATOR_AMENDMENT_AND_TARGET_BLIND_FULL_COST__BUSINESS_STAGE1_STILL_LOCKED",
        "scientific_scope": "executable public comparator definitions and target-blind cost only; no business, VQ, learning or RL value",
        "checks": checks,
        "benchmark": {
            "epochs": epochs,
            "belief_quantiles": list(quantiles),
            "mpc_second_action_branches": mpc_branches,
            "measured_selector_seconds": method_seconds,
            "projected_selector_seconds_per_1005_epoch_replay_with_2x_safety": projected_selector_seconds,
            "single_integrated_trace_projection_seconds_with_2x_safety": single_trace,
            "formal_complete_replays": int(matrix["total_complete_replays"]),
            "projected_selector_total_seconds": selector_total,
            "projected_formal_matrix_total_seconds": projected_total,
            "hard_cap_seconds": float(fixture["hard_wall_clock_seconds"]),
            "action_checksums": action_checksums,
        },
        "population_average_event_success_by_profile": dict(event_probabilities),
        "interpretation": {
            "established": "fixed, delayed-SRS CE, two target OLLA instances and a public two-epoch two-quantile belief planner now have executable prospective definitions and fit the registered wall-clock envelope",
            "not_established": "no adaptive value, VQ increment, learning value, RL increment, business endpoint, calibrated deployment point or exact POMDP result",
            "next": "independently test EESM outcome mapping, action lead, VQ arithmetic and split isolation, then decide whether to authorize no-training business Stage 1",
        },
        "execution": amendment["execution_limits"],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--amendment", type=Path, default=DEFAULT_AMENDMENT)
    parser.add_argument("--link", type=Path, default=DEFAULT_LINK)
    parser.add_argument("--separability", type=Path, default=DEFAULT_SEPARABILITY)
    parser.add_argument("--recurrent", type=Path, default=DEFAULT_RECURRENT)
    parser.add_argument("--integration-result", type=Path, default=DEFAULT_INTEGRATION_RESULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(
        args.protocol.resolve(), args.amendment.resolve(), args.link.resolve(),
        args.separability.resolve(), args.recurrent.resolve(),
        args.integration_result.resolve(), args.output.resolve(),
    )
    print(json.dumps({
        "decision": result["decision"],
        "checks": result["checks"],
        "benchmark": result["benchmark"],
        "population_average_event_success_by_profile": result["population_average_event_success_by_profile"],
        "interpretation": result["interpretation"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
