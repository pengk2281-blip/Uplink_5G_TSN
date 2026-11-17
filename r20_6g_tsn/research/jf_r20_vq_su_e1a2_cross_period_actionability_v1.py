"""Reduced no-training cross-period P/E/R actionability screen.

The screen uses only development keyed tapes.  It fixes the access geometry
already selected by the same-period screen and asks whether public carried
work and observable periodic service debt make aggregate budgets useful beyond
a tuned constant budget and a simple public backlog rule.  It is deliberately
conditional on one existing p_det/p_data coordinate and is not a deployment
or RL result.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research import jf_r20_vq_su_aggregate_causal_runtime_v1 as C
from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    ROOT / "configs" / "jf_r20_vq_su_e1a2_cross_period_actionability_v1.json"
)
PERIODIC_CLASSES = ("A0", "A1", "B0", "B1")


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def service_contract(branch: str) -> Dict[str, Any]:
    service = deepcopy(K.load_contract())
    branches = service["resource_ledger"]["s_residual_branches"]
    if branch not in branches:
        raise ValueError("unknown resource branch")
    service["resource_ledger"]["implemented_s_residual_branch"] = branch
    return service


def build_specs(
    tape: R.TapeRef,
    contract: Mapping[str, Any],
    event_deadline_periods: int,
    service: Mapping[str, Any],
) -> Tuple[K.MessageSpec, ...]:
    model = contract["fixed_model"]
    repeat = service["time_grid"]["su_repeat_ticks"]
    arrival_periods = int(model["arrival_periods"])
    specs = []
    for flow in model["periodic_flows"]:
        for release in range(flow["phase"], arrival_periods, flow["period"]):
            generation = release * repeat
            specs.append(
                K.MessageSpec(
                    f"p:{flow['id']}:{release}",
                    flow["id"],
                    "periodic",
                    generation,
                    generation + flow["deadline_periods"] * repeat,
                    model["event_payload_bytes"],
                    model["event_hop_count"],
                )
            )
    scenario = contract["development_split"]["namespace"]
    mean = float(model["event_poisson_mean"])
    for period in range(arrival_periods):
        count = MC.poisson_from_uniform(
            mean,
            R.keyed_uniform(tape, scenario, "arrival", period, "arrival_process"),
        )
        generation = period * repeat
        for ordinal in range(count):
            specs.append(
                K.MessageSpec(
                    f"e:{period}:{ordinal}",
                    "event",
                    "event",
                    generation,
                    generation + event_deadline_periods * repeat,
                    model["event_payload_bytes"],
                    model["event_hop_count"],
                )
            )
    return tuple(sorted(specs, key=lambda item: (item.generation_tick, item.message_id)))


def outcomes_for(
    tape: R.TapeRef,
    contract: Mapping[str, Any],
    specs: Sequence[K.MessageSpec],
) -> R.KeyedSuOutcomes:
    model = contract["fixed_model"]
    return R.KeyedSuOutcomes(
        tape,
        contract["development_split"]["namespace"],
        Fraction(model["p_det"]),
        Fraction(model["p_data"]),
        {spec.message_id: spec.class_id for spec in specs},
    )


def fixed_geometry_actions(
    contract: Mapping[str, Any], service: Dict[str, Any]
) -> Tuple[A.SuAggregateAction, ...]:
    model = contract["fixed_model"]
    actions = tuple(
        action
        for action in A.enumerate_actions(service)
        if action.n_rb == model["n_rb"] and action.g == model["g"]
    )
    if not actions:
        raise AssertionError("fixed geometry has no aggregate budgets")
    capacity = A.data_lane_capacity(actions[0], 1, service)
    if len(actions) != math.comb(capacity + 2, 2):
        raise AssertionError("fixed-geometry budget menu is incomplete")
    return tuple(sorted(actions, key=lambda item: item.budgets))


def timely_totals(results: Sequence[K.SimulationResult]) -> Dict[str, Tuple[int, int]]:
    totals: MutableMapping[str, list[int]] = defaultdict(lambda: [0, 0])
    for result in results:
        for class_id, (timely, count) in result.timely_by_class().items():
            totals[class_id][0] += timely
            totals[class_id][1] += count
    return {key: (value[0], value[1]) for key, value in sorted(totals.items())}


def rate(pair: Tuple[int, int]) -> float:
    return pair[0] / pair[1] if pair[1] else 0.0


def static_score(totals: Mapping[str, Tuple[int, int]]) -> Tuple[float, float, int]:
    periodic_rates = [rate(totals[class_id]) for class_id in PERIODIC_CLASSES]
    event_rate = rate(totals["event"])
    periodic_timely = sum(totals[class_id][0] for class_id in PERIODIC_CLASSES)
    return min(periodic_rates), event_rate, periodic_timely


def select_stage_fixed_action(
    contract: Mapping[str, Any],
    event_deadline_periods: int,
    response_delay_ticks: int,
    reclaim_mode: str,
    service: Dict[str, Any],
) -> Tuple[A.SuAggregateAction, Dict[str, Tuple[int, int]], int]:
    split = contract["development_split"]
    total_periods = (
        contract["fixed_model"]["arrival_periods"]
        + contract["fixed_model"]["drain_periods"]
    )
    materialized = []
    for tape_index in split["static_tuning_tapes"]:
        tape = R.TapeRef(split["namespace"], tape_index)
        specs = build_specs(tape, contract, event_deadline_periods, service)
        materialized.append((specs, outcomes_for(tape, contract, specs)))
    best_action = None
    best_totals = None
    best_score = None
    evaluations = 0
    for action in fixed_geometry_actions(contract, service):
        results = [
            A.simulate_episode(
                specs,
                (action,) * total_periods,
                outcomes,
                response_delay_ticks=response_delay_ticks,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            for specs, outcomes in materialized
        ]
        evaluations += len(results)
        totals = timely_totals(results)
        score = static_score(totals)
        if best_score is None or score > best_score:
            best_action, best_totals, best_score = action, totals, score
    if best_action is None or best_totals is None:
        raise AssertionError("stage-fixed search returned no action")
    return best_action, best_totals, evaluations


def periodic_release(flow: Mapping[str, int], period: int) -> int:
    return int(period >= flow["phase"] and (period - flow["phase"]) % flow["period"] == 0)


def expected_singleton_reports(mean: float, g: int, p_det: Fraction) -> float:
    return mean * (1.0 - 1.0 / g) ** (mean - 1.0) * float(p_det)


def forecast_demands(
    observation: Mapping[str, Any], contract: Mapping[str, Any]
) -> Tuple[Dict[str, float], float, float]:
    model = contract["fixed_model"]
    next_period = int(observation["selected_action_effective_period"])
    current = observation["current_committed_action"]["budgets"]
    pending_by_class = observation["pending_periodic_fragments_by_class"]
    periodic: Dict[str, float] = {}
    remaining_periodic_budget = int(current[0])
    for flow in sorted(model["periodic_flows"], key=lambda item: item["id"]):
        pending = int(pending_by_class.get(flow["id"], 0))
        served = min(pending, remaining_periodic_budget)
        remaining_periodic_budget -= served
        periodic[flow["id"]] = float(
            pending - served + periodic_release(flow, next_period)
        )

    recovery = float(observation["recovery_fragments"])
    first_attempt = max(
        0.0,
        float(observation["pending_reported_event_fragments"]) - recovery,
    )
    first_after_current = max(0.0, first_attempt - float(current[1]))
    recovery_after_current = max(0.0, recovery - float(current[2]))
    reports = expected_singleton_reports(
        float(model["event_poisson_mean"]),
        int(model["g"]),
        Fraction(model["p_det"]),
    )
    attempted_first = min(first_attempt + reports, float(current[1]))
    expected_recovery = recovery_after_current + attempted_first * (
        1.0 - float(Fraction(model["p_data"]))
    )
    expected_event_first = first_after_current + reports
    return periodic, expected_event_first, expected_recovery


def proportional_budget(
    capacity: int, periodic: float, event: float, recovery: float
) -> Tuple[int, int, int]:
    demand = [max(0.0, periodic), max(0.0, event), max(0.0, recovery)]
    total = math.fsum(demand)
    if total <= capacity:
        budget = [min(capacity, math.ceil(value)) for value in demand]
        while sum(budget) > capacity:
            index = min(
                (i for i, value in enumerate(budget) if value),
                key=lambda i: (demand[i] - budget[i], -i),
            )
            budget[index] -= 1
        budget[1] += capacity - sum(budget)
        return tuple(budget)  # type: ignore[return-value]
    raw = [capacity * value / total for value in demand]
    budget = [math.floor(value) for value in raw]
    order = sorted(range(3), key=lambda i: (raw[i] - budget[i], -i), reverse=True)
    for index in order[: capacity - sum(budget)]:
        budget[index] += 1
    return tuple(budget)  # type: ignore[return-value]


class PublicBacklogPolicy:
    def __init__(
        self,
        contract: Mapping[str, Any],
        service: Dict[str, Any],
        response_delay_ticks: int,
    ) -> None:
        self.contract = contract
        self.service = service
        model = contract["fixed_model"]
        probe = A.SuAggregateAction(model["n_rb"], model["g"], (0, 0, 0))
        self.capacity = A.data_lane_capacity(probe, response_delay_ticks, service)

    def __call__(self, observation: Mapping[str, Any]) -> A.SuAggregateAction:
        periodic, event, recovery = forecast_demands(observation, self.contract)
        budgets = proportional_budget(
            self.capacity, math.fsum(periodic.values()), event, recovery
        )
        model = self.contract["fixed_model"]
        return A.SuAggregateAction(model["n_rb"], model["g"], budgets)


class VqDppPolicy(PublicBacklogPolicy):
    def __init__(
        self,
        contract: Mapping[str, Any],
        service: Dict[str, Any],
        response_delay_ticks: int,
        rho: Mapping[str, float],
    ) -> None:
        super().__init__(contract, service, response_delay_ticks)
        self.rho = dict(rho)
        self.debt = {class_id: 0.0 for class_id in PERIODIC_CLASSES}
        self.last_timely = {class_id: 0 for class_id in PERIODIC_CLASSES}
        self.menu = fixed_geometry_actions(contract, service)

    def _update_debt(self, observation: Mapping[str, Any]) -> None:
        period = int(observation["period"])
        timely = observation["timely_delivered_by_class"]
        if period > 0:
            previous = period - 1
            flows = {flow["id"]: flow for flow in self.contract["fixed_model"]["periodic_flows"]}
            for class_id in PERIODIC_CLASSES:
                delivered = int(timely.get(class_id, 0))
                delta = delivered - self.last_timely[class_id]
                arrivals = periodic_release(flows[class_id], previous)
                self.debt[class_id] = max(
                    0.0,
                    self.debt[class_id] + self.rho[class_id] * arrivals - delta,
                )
                self.last_timely[class_id] = delivered

    def __call__(self, observation: Mapping[str, Any]) -> A.SuAggregateAction:
        self._update_debt(observation)
        periodic, event, recovery = forecast_demands(observation, self.contract)
        total_periodic = math.fsum(periodic.values())
        periodic_pressure = math.fsum(
            (1.0 + self.debt[class_id]) * demand
            for class_id, demand in periodic.items()
        )
        periodic_unit_weight = (
            periodic_pressure / total_periodic if total_periodic else 0.0
        )

        def score(action: A.SuAggregateAction) -> Tuple[float, float, int, int, int]:
            p_budget, e_budget, r_budget = action.budgets
            served_p = min(float(p_budget), total_periodic)
            served_e = min(float(e_budget), event)
            served_r = min(float(r_budget), recovery)
            drift_reward = periodic_unit_weight * served_p + served_e + served_r
            return (
                drift_reward,
                served_p + served_e + served_r,
                e_budget,
                r_budget,
                p_budget,
            )

        return max(self.menu, key=score)


def run_method(
    contract: Mapping[str, Any],
    service: Dict[str, Any],
    event_deadline_periods: int,
    response_delay_ticks: int,
    reclaim_mode: str,
    initial_action: A.SuAggregateAction,
    policy_factory: Callable[[], Callable[[Mapping[str, Any]], A.SuAggregateAction]],
) -> Dict[str, Any]:
    split = contract["development_split"]
    total_periods = (
        contract["fixed_model"]["arrival_periods"]
        + contract["fixed_model"]["drain_periods"]
    )
    results = []
    decided = []
    observations = []
    for tape_index in split["paired_probe_tapes"]:
        tape = R.TapeRef(split["namespace"], tape_index)
        specs = build_specs(tape, contract, event_deadline_periods, service)
        result, obs, _, choices = C.run_causal_episode(
            specs,
            total_periods,
            outcomes_for(tape, contract, specs),
            initial_action,
            policy_factory(),
            response_delay_ticks=response_delay_ticks,
            reclaim_mode=reclaim_mode,
            service_contract=service,
        )
        results.append(result)
        observations.extend(obs)
        decided.extend(choices)
    totals = timely_totals(results)
    unique_budgets = sorted({choice.budgets for choice in decided})
    return {
        "timely_by_class": totals,
        "rates_by_class": {key: rate(value) for key, value in totals.items()},
        "unique_decided_budgets": unique_budgets,
        "distinct_budget_count": len(unique_budgets),
        "decision_count": len(decided),
        "public_observation_checks": {
            "unreported_arrivals_hidden": all(
                row["unreported_event_count_exposed"] is False for row in observations
            ),
            "future_outcomes_hidden": all(
                row["future_outcomes_exposed"] is False for row in observations
            ),
            "timely_delivery_feedback_present": all(
                "timely_delivered_by_class" in row for row in observations
            ),
            "per_class_periodic_backlog_present": all(
                "pending_periodic_fragments_by_class" in row for row in observations
            ),
        },
    }


def comparison(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    gates: Mapping[str, Any],
) -> Dict[str, Any]:
    candidate_rates = candidate["rates_by_class"]
    reference_rates = reference["rates_by_class"]
    periodic_margins = {
        class_id: candidate_rates[class_id] - reference_rates[class_id]
        for class_id in PERIODIC_CLASSES
    }
    protected = all(
        margin >= -float(gates["periodic_relative_no_harm"]) - 1e-15
        for margin in periodic_margins.values()
    )
    event_gain = candidate_rates["event"] - reference_rates["event"]
    reference_miss = 1.0 - reference_rates["event"]
    relative = event_gain / reference_miss if reference_miss > 0 else 0.0
    clears = (
        protected
        and event_gain >= float(gates["absolute_event_miss_reduction"])
        and relative >= float(gates["relative_event_miss_reduction"])
    )
    return {
        "periodic_rate_margins": periodic_margins,
        "periodic_protection_pass": protected,
        "absolute_event_miss_reduction": event_gain,
        "relative_event_miss_reduction": relative,
        "event_gates_pass": clears,
    }


def analyze_cell(
    contract: Mapping[str, Any],
    event_deadline_periods: int,
    response_delay_ticks: int,
    reclaim_mode: str,
) -> Dict[str, Any]:
    model = contract["fixed_model"]
    service = service_contract(model["resource_branch"])
    fixed_action, fixed_tune_totals, static_evaluations = select_stage_fixed_action(
        contract,
        event_deadline_periods,
        response_delay_ticks,
        reclaim_mode,
        service,
    )
    rho = {
        class_id: max(0.0, rate(fixed_tune_totals[class_id]) - 0.001)
        for class_id in PERIODIC_CLASSES
    }
    fixed = run_method(
        contract,
        service,
        event_deadline_periods,
        response_delay_ticks,
        reclaim_mode,
        fixed_action,
        lambda: (lambda _observation: fixed_action),
    )
    backlog = run_method(
        contract,
        service,
        event_deadline_periods,
        response_delay_ticks,
        reclaim_mode,
        fixed_action,
        lambda: PublicBacklogPolicy(contract, service, response_delay_ticks),
    )
    vq = run_method(
        contract,
        service,
        event_deadline_periods,
        response_delay_ticks,
        reclaim_mode,
        fixed_action,
        lambda: VqDppPolicy(contract, service, response_delay_ticks, rho),
    )
    gates = contract["gates"]
    backlog_vs_fixed = comparison(backlog, fixed, gates)
    vq_vs_fixed = comparison(vq, fixed, gates)
    vq_vs_backlog = comparison(vq, backlog, gates)
    variation_required = int(gates["action_variation_min_distinct_budgets"])
    return {
        "event_deadline_periods": event_deadline_periods,
        "response_delay_ticks": response_delay_ticks,
        "reclaim_mode": reclaim_mode,
        "fixed_geometry": {"n_rb": model["n_rb"], "g": model["g"]},
        "data_lane_capacity": sum(fixed_action.budgets),
        "static_candidate_tape_evaluations": static_evaluations,
        "selected_stage_fixed_budget": fixed_action.budgets,
        "stage_fixed_tuning_timely_by_class": fixed_tune_totals,
        "rho": rho,
        "methods": {"stage_fixed": fixed, "public_backlog": backlog, "vq_dpp": vq},
        "comparisons": {
            "public_backlog_vs_stage_fixed": backlog_vs_fixed,
            "vq_dpp_vs_stage_fixed": vq_vs_fixed,
            "vq_dpp_vs_public_backlog": vq_vs_backlog,
        },
        "actionability": {
            "public_backlog_varies": backlog["distinct_budget_count"] >= variation_required,
            "vq_dpp_varies": vq["distinct_budget_count"] >= variation_required,
            "public_backlog_protected_gain": backlog_vs_fixed["event_gates_pass"],
            "vq_dpp_protected_gain": vq_vs_fixed["event_gates_pass"],
            "vq_dpp_protected_increment_over_public": vq_vs_backlog["event_gates_pass"],
        },
    }


def run_screen(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    started = time.perf_counter()
    model = contract["fixed_model"]
    cells = [
        analyze_cell(contract, deadline, delay, reclaim)
        for deadline in model["event_deadline_periods"]
        for delay in model["response_delay_ticks"]
        for reclaim in model["reclaim_modes"]
    ]
    vq_increment = [
        cell
        for cell in cells
        if cell["actionability"]["vq_dpp_protected_increment_over_public"]
    ]
    simple_gain = [
        cell
        for cell in cells
        if cell["actionability"]["public_backlog_protected_gain"]
    ]
    vq_gain = [
        cell for cell in cells if cell["actionability"]["vq_dpp_protected_gain"]
    ]
    if vq_increment:
        status = "PASS_REDUCED_VQ_RESIDUAL__REQUIRE_SHORT_PLANNING_BEFORE_RL"
    elif simple_gain:
        status = "SIMPLE_PUBLIC_BACKLOG_CONTROL_COVERS_REDUCED_VALUE__NO_RL_ADMISSION"
    elif vq_gain:
        status = "REDUCED_VQ_ROLE_WITHOUT_RL_GAP__REQUIRE_STRONG_CONTROL_REVIEW"
    else:
        status = "NO_PROTECTED_CROSS_PERIOD_BUDGET_VALUE_IN_REDUCED_CONDITIONAL_SCREEN"
    controls = {
        "cell_count_matches_contract": len(cells) == contract["execution_bounds"]["cell_count"],
        "fixed_geometry_preserved": all(
            cell["fixed_geometry"] == {"n_rb": model["n_rb"], "g": model["g"]}
            for cell in cells
        ),
        "all_public_observation_checks_pass": all(
            all(method["public_observation_checks"].values())
            for cell in cells
            for method in cell["methods"].values()
        ),
        "training_updates": 0,
        "evaluation_tape_accesses": 0,
        "confirmation_accesses": 0,
    }
    return {
        "protocol_id": contract["id"],
        "status": status,
        "elapsed_seconds": time.perf_counter() - started,
        "cell_count": len(cells),
        "vq_increment_cell_count": len(vq_increment),
        "public_rule_gain_cell_count": len(simple_gain),
        "vq_gain_cell_count": len(vq_gain),
        "cells": cells,
        "controls": controls,
        "claim_boundary": {
            "established": "reduced conditional cross-period P/E/R actionability relative to an enumerated constant budget and two public causal controls",
            "not_established": "calibrated Rel-20 deployment value, full four-phase static optimum, short-planning gap, VQ-guided RL benefit, generalization, or B-layer contribution",
            "next_step": contract["decision"][
                "vq_increment"
                if vq_increment
                else "simple_control"
                if simple_gain
                else "no_actionable_value"
                if not vq_gain
                else "conditional_only"
            ],
        },
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(run_screen(load_contract(args.contract)), ensure_ascii=False, indent=2)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
