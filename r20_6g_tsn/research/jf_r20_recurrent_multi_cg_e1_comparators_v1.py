"""Strong-comparator kernels and target-blind cost preflight for recurrent E1.

The module deliberately does not execute the formal business-value experiment.
It provides causal policies, bounded static-search helpers, diagnostic-ceiling
reducers and a full-horizon timing fixture that discards endpoint outcomes.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_v1 as E1
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as S
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_comparator_preflight_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_recurrent_multi_cg_e1_comparator_preflight_v1/preflight.json"
JointAction = E1.JointAction


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stable_argmax(values: Sequence[float]) -> int:
    if not values:
        raise ValueError("empty score sequence")
    return max(range(len(values)), key=lambda index: (values[index], -index))


def beta_expected_counts(e1_config: Mapping[str, Any], family_id: str = "BETA10000") -> Tuple[float, ...]:
    family = next(row for row in e1_config["fixed_model"]["arrival_families"] if row["id"] == family_id)
    if family["kind"] != "finite_beta":
        raise ValueError("phase-aware profile requires a finite-beta family")
    probabilities = S.beta_subframe_probabilities(
        int(family["alpha"]), int(family["beta"]), int(family["epochs"]),
    )
    population = int(family["population"])
    return tuple(population * probability for probability in probabilities)


def intensity_quantile_bins(profile: Sequence[float], bins: int = 4) -> Tuple[int, ...]:
    """Assign source-known intensities to deterministic empirical quantile bins."""
    if bins < 2 or not profile:
        raise ValueError("at least two bins and a non-empty profile are required")
    ordered = sorted(float(value) for value in profile)
    cuts = [ordered[min(len(ordered) - 1, math.ceil(len(ordered) * k / bins) - 1)] for k in range(1, bins)]
    return tuple(bisect.bisect_right(cuts, float(value)) for value in profile)


@dataclass
class PhaseAwareStaticPolicy:
    """Precommitted Beta-phase schedule; it never consumes realized feedback."""

    action_by_bin: Tuple[int, ...]
    phase_bins: Tuple[int, ...]

    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int:
        del public
        target_period = period + 1
        phase_bin = self.phase_bins[target_period] if target_period < len(self.phase_bins) else 0
        action = int(self.action_by_bin[phase_bin])
        if not 0 <= action < len(actions):
            raise IndexError("phase-static action outside bank")
        return action


def _public_attempts(public: Mapping[str, Any]) -> int:
    previous = public["previous"]
    return int(previous["detected"]) + int(previous["failed_reports"])


def _reported_backlog(public: Mapping[str, Any]) -> int:
    return sum(int(value) for value in public["reported_backlog"].values())


def _data_centroid(action: JointAction) -> float:
    data = action[1]
    total = sum(data)
    return sum(index * count for index, count in enumerate(data)) / total


def _surrogate_score(
    action: JointAction,
    cell: E1.CapacityCell,
    hidden_pressure: float,
    reported_backlog: float,
    event_debt: float,
    periodic_debt: float,
    use_vq: bool,
    horizon: int,
) -> float:
    """Model-based public-belief score, not a business endpoint or oracle value."""
    outstanding = max(0.0, float(hidden_pressure))
    ready = max(0.0, float(reported_backlog))
    discovery_value = 0.0
    service_value = 0.0
    cb, data = action
    for window, (cb_units, data_units) in enumerate(zip(cb, data)):
        if cb_units > 0 and outstanding > 0:
            choices = cb_units * cell.s
            discovered = outstanding * math.exp(-outstanding / choices) * float(cell.p_det)
            discovered = min(outstanding, max(0.0, discovered))
            outstanding -= discovered
            # The registered response delay is shorter than one 1/8-ms window,
            # so discoveries are conservatively made data-ready from the next window.
            discovery_value += discovered * (8 - window) / 8.0
            if window < 7:
                ready += discovered
        served = min(ready, float(data_units))
        ready -= served
        service_value += served * (8 - window) / 8.0
    score = discovery_value + service_value - 0.25 * outstanding - 0.125 * ready
    if horizon > 1:
        score += (1.0 - 0.25 / horizon) * (
            max(0.0, hidden_pressure - outstanding) + max(0.0, reported_backlog - ready)
        )
    if use_vq:
        # Matched MaxWeight term: the no-VQ and VQ versions share every other
        # estimator, model and tie-break. Event debt favours early discovery;
        # periodic debt favours early data opportunities.
        score -= 0.05 * event_debt * E1._cb_centroid(action)
        score -= 0.02 * periodic_debt * _data_centroid(action)
    return score


@dataclass
class EwmaMlePolicy:
    cell: E1.CapacityCell
    initial_pressure: float = 10.0
    alpha: float = 0.5
    use_vq: bool = False
    profile: Tuple[float, ...] = ()
    estimate: float | None = None

    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int:
        observed = float(_public_attempts(public))
        if self.estimate is None:
            self.estimate = float(self.initial_pressure)
        if period > 0:
            self.estimate = self.alpha * observed + (1.0 - self.alpha) * self.estimate
        target = period + 1
        phase_mean = self.profile[target] if target < len(self.profile) else 0.0
        pressure = max(self.estimate, phase_mean)
        event_debt = sum(int(value) for value in public["registered_event_vq"].values())
        periodic_debt = sum(int(value) for value in public["periodic_vq"].values())
        values = [
            _surrogate_score(
                action, self.cell, pressure, _reported_backlog(public), event_debt,
                periodic_debt, self.use_vq, 1,
            )
            for action in actions
        ]
        return _stable_argmax(values)


@dataclass
class DiscountedGammaPoissonPolicy:
    """Causal Gamma-Poisson filter with a preregistered half-life discount."""

    cell: E1.CapacityCell
    prior_mean: float = 10.0
    discount: float = 0.5
    use_vq: bool = False
    profile: Tuple[float, ...] = ()
    shape: float | None = None
    rate: float | None = None

    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int:
        if self.shape is None or self.rate is None:
            self.shape, self.rate = float(self.prior_mean), 1.0
        if period > 0:
            self.shape = self.discount * self.shape + float(_public_attempts(public))
            self.rate = self.discount * self.rate + 1.0
        posterior = self.shape / self.rate
        target = period + 1
        phase_mean = self.profile[target] if target < len(self.profile) else 0.0
        pressure = max(posterior, phase_mean)
        event_debt = sum(int(value) for value in public["registered_event_vq"].values())
        periodic_debt = sum(int(value) for value in public["periodic_vq"].values())
        values = [
            _surrogate_score(
                action, self.cell, pressure, _reported_backlog(public), event_debt,
                periodic_debt, self.use_vq, 1,
            )
            for action in actions
        ]
        return _stable_argmax(values)


@dataclass
class ShortBeliefMpcPolicy(DiscountedGammaPoissonPolicy):
    horizon: int = 2

    def select(self, period: int, public: Mapping[str, Any], actions: Sequence[JointAction]) -> int:
        if self.horizon != 2:
            raise ValueError("v1 bounded belief MPC is frozen to two epochs")
        if self.shape is None or self.rate is None:
            self.shape, self.rate = float(self.prior_mean), 1.0
        if period > 0:
            self.shape = self.discount * self.shape + float(_public_attempts(public))
            self.rate = self.discount * self.rate + 1.0
        posterior = self.shape / self.rate
        target = period + 1
        phase_mean = self.profile[target] if target < len(self.profile) else 0.0
        next_mean = self.profile[target + 1] if target + 1 < len(self.profile) else phase_mean
        pressure = max(posterior, phase_mean) + 0.5 * next_mean
        event_debt = sum(int(value) for value in public["registered_event_vq"].values())
        periodic_debt = sum(int(value) for value in public["periodic_vq"].values())
        values = [
            _surrogate_score(
                action, self.cell, pressure, _reported_backlog(public), event_debt,
                periodic_debt, self.use_vq, self.horizon,
            )
            for action in actions
        ]
        return _stable_argmax(values)


def pareto_indices(rows: Sequence[Mapping[str, float]], metrics: Sequence[str]) -> Tuple[int, ...]:
    """Exact deterministic maximization front for already-computed dev summaries."""
    keep = []
    for left, row in enumerate(rows):
        dominated = False
        for right, other in enumerate(rows):
            if left == right:
                continue
            weak = all(float(other[name]) >= float(row[name]) for name in metrics)
            strict = any(float(other[name]) > float(row[name]) for name in metrics)
            if weak and strict:
                dominated = True
                break
        if not dominated:
            keep.append(left)
    return tuple(keep)


def bounded_phase_coordinate_search(
    action_count: int,
    evaluate: Callable[[Tuple[int, ...]], float],
    bins: int = 4,
    passes: int = 2,
) -> Tuple[Tuple[int, ...], int]:
    """Predeclared bounded search; it makes no global-optimum claim."""
    mapping = [0] * bins
    evaluations = 1
    best = float(evaluate(tuple(mapping)))
    for _ in range(passes):
        changed = False
        for phase_bin in range(bins):
            local_best = best
            local_action = mapping[phase_bin]
            for action in range(action_count):
                if action == mapping[phase_bin]:
                    continue
                candidate = list(mapping)
                candidate[phase_bin] = action
                value = float(evaluate(tuple(candidate)))
                evaluations += 1
                if value > local_best:
                    local_best, local_action = value, action
            if local_action != mapping[phase_bin]:
                mapping[phase_bin] = local_action
                best = local_best
                changed = True
        if not changed:
            break
    return tuple(mapping), evaluations


def grouped_diagnostic_ceiling(
    counterfactual_rows: Sequence[Mapping[str, Any]],
    state_key: str,
    objective_key: str,
) -> Dict[str, int]:
    """Reduce a complete counterfactual table to an ex-post diagnostic policy.

    The caller must supply every legal action for each state group.  This reducer
    is intentionally separate from deployable policies and is never called by
    the target-blind cost fixture.
    """
    grouped: MutableMapping[str, MutableMapping[int, list[float]]] = {}
    for row in counterfactual_rows:
        group = str(row[state_key])
        action = int(row["action"])
        grouped.setdefault(group, {}).setdefault(action, []).append(float(row[objective_key]))
    selected = {}
    for group, action_rows in sorted(grouped.items()):
        means = {action: sum(values) / len(values) for action, values in action_rows.items()}
        selected[group] = max(means, key=lambda action: (means[action], -action))
    return selected


def _cost_policies(
    cell: E1.CapacityCell,
    e1_config: Mapping[str, Any],
    actions: Sequence[JointAction],
) -> Tuple[Tuple[str, E1.RecurrentPolicy], ...]:
    profile = beta_expected_counts(e1_config)
    phase_policy = structural_phase_static_policy(cell, e1_config, actions)
    bins = phase_policy.phase_bins
    structural = list(phase_policy.action_by_bin)
    return (
        ("constant_static_cost_only", E1.StaticPolicy(0)),
        ("beta_phase_static_cost_only", PhaseAwareStaticPolicy(tuple(structural), bins)),
        ("ewma_mle", EwmaMlePolicy(cell, profile=profile)),
        ("discounted_gamma_poisson", DiscountedGammaPoissonPolicy(cell, profile=profile)),
        ("matched_no_vq", EwmaMlePolicy(cell, profile=profile, use_vq=False)),
        ("matched_vq_maxweight", EwmaMlePolicy(cell, profile=profile, use_vq=True)),
        ("short_belief_mpc_h2", ShortBeliefMpcPolicy(cell, profile=profile, use_vq=True)),
    )


def structural_phase_static_policy(
    cell: E1.CapacityCell,
    e1_config: Mapping[str, Any],
    actions: Sequence[JointAction],
) -> PhaseAwareStaticPolicy:
    """Build the outcome-blind phase baseline from the frozen source model."""
    profile = beta_expected_counts(e1_config)
    bins = intensity_quantile_bins(profile)
    structural = []
    for phase_bin in range(4):
        values = [value for value, assigned in zip(profile, bins) if assigned == phase_bin]
        pressure = sum(values) / len(values) if values else 0.0
        structural.append(_stable_argmax([
            _surrogate_score(action, cell, pressure, 0.0, 0.0, 0.0, False, 1)
            for action in actions
        ]))
    return PhaseAwareStaticPolicy(tuple(structural), bins)


def run_preflight(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter()
    config = load(config_path)
    e1_path = ROOT / config["parent_e1_config"]
    e1_config = E1.load(e1_path)
    _, base, _ = E1.base_contract(e1_config)
    cell_map = {cell.cell_id: cell for cell in E1.capacity_cells(e1_config)}
    cost = config["target_blind_cost_preflight"]
    cell = cell_map[str(cost["cell"])]
    actions = E1.candidate_actions(cell, e1_config)
    runs = []
    for name, policy in _cost_policies(cell, e1_config, actions):
        tape = R.TapeRef(str(config["id"]), int(cost["tape"]))
        run_started = time.perf_counter()
        result, decisions = E1.simulate_policy(
            tape, cell, policy, e1_config, base, actions,
            str(cost["arrival_family"]), str(cost["event_class"]),
            int(cost["arrival_periods"]), int(cost["drain_periods"]),
        )
        elapsed = time.perf_counter() - run_started
        # Do not call timely_by_class or any other endpoint metric here.  The
        # object is retained only long enough to verify workload mechanics.
        runs.append({
            "policy": name,
            "wall_clock_seconds": elapsed,
            "decision_epochs": len(decisions),
            "message_count": len(result.messages),
            "endpoint_metrics_read": False,
        })
    total = time.perf_counter() - started
    if total > float(cost["maximum_wall_clock_seconds"]):
        raise TimeoutError("target-blind comparator cost preflight exceeded its wall-clock bound")
    if any(row["decision_epochs"] != int(cost["arrival_periods"]) + int(cost["drain_periods"]) for row in runs):
        raise AssertionError("cost preflight did not complete the requested horizon")
    return {
        "id": config["id"],
        "decision": "PASS_STRONG_COMPARATOR_KERNELS_AND_TARGET_BLIND_COST_PREFLIGHT__FORMAL_E1_STILL_LOCKED",
        "scope": "implementation and timing evidence only; no endpoint, adaptive, VQ, learning, RL or deployment claim",
        "information_fix": {
            "public_collision_truth_exposed": False,
            "public_delayed_detected_and_failed_report_counts": True,
            "raw_collision_labels_offline_only": True,
        },
        "implemented": [
            "constant static policy and Pareto reducer",
            "Beta phase-aware precommitted policy and bounded coordinate-search kernel",
            "public EWMA/MLE pressure controller",
            "public discounted Gamma-Poisson controller",
            "matched no-VQ and VQ-MaxWeight pair",
            "two-epoch short-belief MPC surrogate",
            "public/full-state ex-post diagnostic ceiling reducer",
        ],
        "not_claimed": [
            "the cost-only static indices are development-optimized",
            "the bounded phase search is globally optimal",
            "the short-belief surrogate is an exact POMDP solution",
            "either diagnostic reducer is a deployable controller",
        ],
        "cost_fixture": {
            "cell": cell.cell_id,
            "receiver_cost_signature": list(cell.receiver_cost_signature),
            "arrival_family": cost["arrival_family"],
            "event_class": cost["event_class"],
            "arrival_periods": int(cost["arrival_periods"]),
            "drain_periods": int(cost["drain_periods"]),
            "endpoint_metrics_read": False,
            "runs": runs,
            "maximum_single_policy_seconds": max(row["wall_clock_seconds"] for row in runs),
            "total_wall_clock_seconds": total,
        },
        "controls": {
            "formal_execution_authorized": bool(e1_config["data_and_execution"]["formal_execution_authorized"]),
            "training_updates": int(e1_config["data_and_execution"]["training_updates"]),
            "evaluation_or_confirmation_accesses": int(e1_config["data_and_execution"]["evaluation_or_confirmation_accesses"]),
        },
        "reproducibility": {
            "config": str(config_path.relative_to(ROOT)),
            "config_sha256": E1.sha256(config_path),
            "parent_e1_config": str(e1_path.relative_to(ROOT)),
            "parent_e1_config_sha256": E1.sha256(e1_path),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "script_sha256": E1.sha256(Path(__file__).resolve()),
        },
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_preflight(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": result["decision"],
        "maximum_single_policy_seconds": result["cost_fixture"]["maximum_single_policy_seconds"],
        "total_wall_clock_seconds": result["cost_fixture"]["total_wall_clock_seconds"],
        "controls": result["controls"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
