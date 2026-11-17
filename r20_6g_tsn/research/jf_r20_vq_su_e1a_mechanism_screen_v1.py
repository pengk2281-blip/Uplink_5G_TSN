"""Exact same-period value-of-current-demand screen for the SU successor.

This is a deliberately narrow, no-training E1-A mechanism screen.  It does not
simulate the end-to-end CQF system and therefore cannot adjudicate carried
backlog, recovery, periodic-debt VQ, or RL value.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_e1a_mechanism_screen_v1.json"
_SINGLETON_STATES: Dict[int, Dict[Tuple[int, int, int], float]] = {}
_SINGLETON_DISTRIBUTIONS: Dict[int, list[Dict[int, float]]] = {}


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def singleton_distribution(n: int, g: int) -> Mapping[int, float]:
    """Finite-state distribution of singleton bins after n labelled users choose g bins."""
    if n < 0 or g < 1:
        raise ValueError("n must be nonnegative and g must be positive")
    if g not in _SINGLETON_STATES:
        _SINGLETON_STATES[g] = {(g, 0, 0): 1.0}
        _SINGLETON_DISTRIBUTIONS[g] = [{0: 1.0}]
    states = _SINGLETON_STATES[g]
    distributions = _SINGLETON_DISTRIBUTIONS[g]
    while len(distributions) <= n:
        updated: Dict[Tuple[int, int, int], float] = defaultdict(float)
        for (empty, single, multi), probability in states.items():
            if empty:
                updated[(empty - 1, single + 1, multi)] += probability * empty / g
            if single:
                updated[(empty, single - 1, multi + 1)] += probability * single / g
            if multi:
                updated[(empty, single, multi)] += probability * multi / g
        states = dict(updated)
        distribution: Dict[int, float] = defaultdict(float)
        for (_, single, _), probability in states.items():
            distribution[single] += probability
        if not math.isclose(math.fsum(distribution.values()), 1.0, abs_tol=2e-13):
            raise AssertionError("singleton distribution is not normalized")
        distributions.append(dict(sorted(distribution.items())))
    _SINGLETON_STATES[g] = states
    return distributions[n]


@lru_cache(maxsize=None)
def expected_capped_binomial(trials: int, probability: Fraction, cap: int) -> float:
    if trials < 0 or cap < 0 or not 0 <= probability <= 1:
        raise ValueError("invalid capped-binomial coordinates")
    if cap == 0 or trials == 0 or probability == 0:
        return 0.0
    if probability == 1:
        return float(min(trials, cap))
    p = float(probability)
    expectation = 0.0
    for successes in range(trials + 1):
        mass = (
            math.comb(trials, successes)
            * p**successes
            * (1.0 - p) ** (trials - successes)
        )
        expectation += min(successes, cap) * mass
    return expectation


def expected_immediate_completions(
    n: int,
    g: int,
    detection_probability: Fraction,
    data_success_probability: Fraction,
    event_capacity: int,
) -> float:
    return math.fsum(
        singleton_mass
        * expected_capped_binomial(singletons, detection_probability, event_capacity)
        * float(data_success_probability)
        for singletons, singleton_mass in singleton_distribution(n, g).items()
    )


def poisson_masses(mean: float, support_max: int) -> Tuple[Tuple[float, ...], float]:
    if mean <= 0 or support_max < 0:
        raise ValueError("invalid Poisson coordinates")
    masses = [math.exp(-mean)]
    for n in range(support_max):
        masses.append(masses[-1] * mean / (n + 1))
    next_mass = masses[-1] * mean / (support_max + 1)
    ratio_bound = mean / (support_max + 2)
    tail_upper = next_mass / (1.0 - ratio_bound)
    return tuple(masses), tail_upper


def service_contract_for_branch(branch: str) -> Dict[str, Any]:
    service = K.load_contract()
    branches = service["resource_ledger"]["s_residual_branches"]
    if branch not in branches:
        raise ValueError("unknown resource branch")
    service["resource_ledger"]["implemented_s_residual_branch"] = branch
    return service


def geometry_actions(service: Dict[str, Any]) -> Tuple[Tuple[int, int, int], ...]:
    resource = service["resource_ledger"]
    actions = []
    for n_rb in resource["cb_n_rb_options"]:
        for g in range(1, resource["controlled_rbs"] // n_rb + 1):
            probe = A.SuAggregateAction(n_rb, g, (0, 0, 0))
            actions.append((n_rb, g, A.data_lane_capacity(probe, 1, service)))
    return tuple(actions)


def analyze_cell(
    branch: str,
    periodic_reserve: int,
    p_det: Fraction,
    p_data: Fraction,
    mean: float,
    support_max: int,
) -> Dict[str, Any]:
    service = service_contract_for_branch(branch)
    actions = geometry_actions(service)
    values_by_action: Dict[Tuple[int, int], Tuple[float, ...]] = {}
    for n_rb, g, capacity in actions:
        event_capacity = max(0, capacity - periodic_reserve)
        values_by_action[(n_rb, g)] = tuple(
            expected_immediate_completions(
                n, g, p_det, p_data, event_capacity
            )
            for n in range(support_max + 1)
        )

    masses, tail = poisson_masses(mean, support_max)
    static_expected = {
        action: math.fsum(mass * float(value) for mass, value in zip(masses, values))
        for action, values in values_by_action.items()
    }
    static_action = max(
        static_expected,
        key=lambda action: (static_expected[action], action[1], -action[0]),
    )
    static_value = static_expected[static_action]
    oracle_actions = []
    oracle_values = []
    for n in range(support_max + 1):
        action = max(
            values_by_action,
            key=lambda candidate: (
                values_by_action[candidate][n], candidate[1], -candidate[0]
            ),
        )
        oracle_actions.append(action)
        oracle_values.append(values_by_action[action][n])
    oracle_value = math.fsum(
        mass * float(value) for mass, value in zip(masses, oracle_values)
    )
    gain = max(0.0, oracle_value - static_value)
    static_miss_rate = max(0.0, 1.0 - static_value / mean)
    absolute_miss_reduction = gain / mean
    relative_miss_reduction = (
        absolute_miss_reduction / static_miss_rate if static_miss_rate else 0.0
    )
    switch_points = []
    previous = None
    for n, action in enumerate(oracle_actions):
        if action != previous:
            switch_points.append({"n": n, "n_rb": action[0], "g": action[1]})
            previous = action
    return {
        "branch": branch,
        "periodic_reserve": periodic_reserve,
        "p_det": str(p_det),
        "p_data": str(p_data),
        "static_action": {"n_rb": static_action[0], "g": static_action[1]},
        "static_expected_completions": static_value,
        "oracle_expected_completions": oracle_value,
        "expected_completion_gain": gain,
        "absolute_miss_reduction": absolute_miss_reduction,
        "relative_miss_reduction": relative_miss_reduction,
        "oracle_switch_points": switch_points,
        "poisson_tail_mass": tail,
    }


def run_screen(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    model = contract["model_slice"]
    mean = float(model["event_poisson_mean"])
    axis = tuple(Fraction(value) for value in model["probability_grid"])
    reserves = tuple(sorted(set(model["periodic_first_attempt_reserve_by_phase"])))
    cells = [
        analyze_cell(branch, reserve, p_det, p_data, mean, model["poisson_support_max"])
        for branch in model["resource_branches"]
        for reserve in reserves
        for p_det in axis
        for p_data in axis
    ]
    gates = contract["registered_gates"]
    informative = [cell for cell in cells if Fraction(cell["p_det"]) and Fraction(cell["p_data"])]
    passing = [
        cell
        for cell in informative
        if cell["absolute_miss_reduction"] >= gates["absolute_miss_reduction"]
        and cell["relative_miss_reduction"] >= gates["relative_miss_reduction"]
    ]
    max_cell = max(
        informative,
        key=lambda cell: (
            cell["absolute_miss_reduction"], cell["relative_miss_reduction"]
        ),
    )
    status = (
        "PASS_SAME_PERIOD_CURRENT_DEMAND_INFORMATION_VALUE__REQUIRE_CAUSAL_RULE"
        if passing
        else "NO_BUSINESS_SCALE_SAME_PERIOD_CURRENT_DEMAND_VALUE__TEST_CROSS_PERIOD_BACKLOG_DEBT"
    )
    return {
        "protocol_id": contract["id"],
        "status": status,
        "method": "finite-state occupancy recurrence and closed binomial expectation with no Monte Carlo sampling",
        "cell_count": len(cells),
        "informative_cell_count": len(informative),
        "passing_cell_count": len(passing),
        "maximum_information_value_cell": max_cell,
        "cells": cells,
        "controls": {
            "all_registered_geometries_enumerated": all(
                len(geometry_actions(service_contract_for_branch(branch))) == (72 if branch == "frequency_disjoint_coexistence" else 72)
                for branch in model["resource_branches"]
            ),
            "probability_grid_is_conditional_only": True,
            "evaluation_tape_accesses": 0,
            "controllers_evaluated": 0,
            "training_updates": 0,
        },
        "claim_boundary": {
            "established": "same-period value of observing current new-event count before choosing contention geometry, within the registered SU radio slice",
            "not_established": "end-to-end control value, causal backlog value, VQ usefulness, RL incremental value, or a calibrated deployment region",
            "next_step": contract["next_decision"]["if_gate_passes" if passing else "if_gate_fails"],
        },
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(run_screen(load_contract(args.contract)), ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
