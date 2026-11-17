"""Machine-checkable structural preflight for the SU static Pareto protocol."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple, TypeVar

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "jf_r20_vq_su_static_pareto_protocol_v1.json"
T = TypeVar("T")


@dataclass(frozen=True)
class StaticCalendar:
    actions: Tuple[A.SuAggregateAction, ...]

    def __post_init__(self) -> None:
        if len(self.actions) != 4:
            raise ValueError("a static calendar must contain exactly four phase actions")

    def applied(self, period: int) -> A.SuAggregateAction:
        if period < 0:
            raise ValueError("period must be nonnegative")
        return self.actions[period % 4]

    def decision(self, period: int) -> A.SuAggregateAction:
        if period < 0:
            raise ValueError("period must be nonnegative")
        return self.actions[(period + 1) % 4]


@dataclass(frozen=True)
class StaticMetricVector:
    event_rate: float
    periodic_rates: Tuple[float, float, float, float]

    def values(self) -> Tuple[float, ...]:
        return (self.event_rate,) + self.periodic_rates


def load_protocol(path: Path = DEFAULT_PROTOCOL) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_calendar(
    calendar: StaticCalendar,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
) -> None:
    for action in calendar.actions:
        A.validate_action(action, response_delay_ticks, service_contract)


def dominates(left: StaticMetricVector, right: StaticMetricVector) -> bool:
    left_values = left.values()
    right_values = right.values()
    return all(x >= y for x, y in zip(left_values, right_values)) and any(
        x > y for x, y in zip(left_values, right_values)
    )


def nondominated(
    labelled_metrics: Sequence[Tuple[T, StaticMetricVector]],
) -> Tuple[Tuple[T, StaticMetricVector], ...]:
    frontier: List[Tuple[T, StaticMetricVector]] = []
    for index, candidate in enumerate(labelled_metrics):
        if any(
            dominates(other_metrics, candidate[1])
            for other_index, (_, other_metrics) in enumerate(labelled_metrics)
            if other_index != index
        ):
            continue
        frontier.append(candidate)
    return tuple(frontier)


def rho_from_static(
    periodic_rates: Sequence[float], tolerance: float = 0.001
) -> Tuple[float, ...]:
    if len(periodic_rates) != 4:
        raise ValueError("four periodic-flow rates are required")
    if tolerance < 0 or any(rate < 0 or rate > 1 for rate in periodic_rates):
        raise ValueError("rates and tolerance lie outside their admissible range")
    return tuple(max(0.0, rate - tolerance) for rate in periodic_rates)


def preflight_summary(protocol: Dict[str, Any] | None = None) -> Dict[str, Any]:
    protocol = load_protocol() if protocol is None else protocol
    service = K.load_contract()
    menu = A.enumerate_actions(service)
    conservative = deepcopy(service)
    conservative["resource_ledger"]["implemented_s_residual_branch"] = (
        "conservative_cb_exclusive"
    )
    conservative_count = A.aggregate_action_count(conservative)
    calendar = StaticCalendar((menu[0], menu[1], menu[2], menu[3]))
    validate_calendar(calendar, 2208, service)

    applied = tuple(calendar.applied(period) for period in range(8))
    decided = tuple(calendar.decision(period) for period in range(8))
    labelled = (
        ("event_extreme", StaticMetricVector(0.9, (0.7, 0.7, 0.7, 0.7))),
        ("balanced", StaticMetricVector(0.8, (0.8, 0.8, 0.8, 0.8))),
        ("dominated", StaticMetricVector(0.7, (0.7, 0.7, 0.7, 0.7))),
    )
    frontier = nondominated(labelled)
    branch_count = (
        len(protocol["common_branches"]["resource"])
        * len(protocol["common_branches"]["fast_service"])
    )
    controls = {
        "four_phase_calendar_is_precommitted_with_one_period_lead": (
            applied[:4] == calendar.actions
            and decided[:3] == calendar.actions[1:4]
            and decided[3] == calendar.actions[0]
        ),
        "complete_aggregate_menu_is_used": (
            len(menu) == A.aggregate_action_count(service) == 34632
            and conservative_count == 31320
        ),
        "componentwise_pareto_dominance_is_enforced": (
            tuple(label for label, _ in frontier) == ("event_extreme", "balanced")
        ),
        "pointwise_rho_preserves_relative_semantics": (
            rho_from_static((1.0, 0.8, 0.001, 0.0))
            == (0.999, 0.799, 0.0, 0.0)
        ),
        "resource_and_reclaim_matrix_is_complete": branch_count == 4,
        "adaptive_methods_follow_static_and_non_rl_comparators": (
            protocol["fair_comparator_order"][-1].startswith("VQ-guided RL")
            and "VQ-DPP" in protocol["fair_comparator_order"][2]
        ),
        "business_execution_remains_closed": all(
            value == 0 for value in protocol["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_SU_STATIC_PARETO_STRUCTURE__NAIVE_REPLAY_STOPPED_REQUIRE_SUCCESSOR_EVALUATOR",
        "controls": controls,
        "aggregate_action_count": {
            "frequency_disjoint_coexistence": len(menu),
            "conservative_cb_exclusive": conservative_count,
        },
        "constant_calendar_exact_scan_count": {
            "frequency_disjoint_coexistence": len(menu),
            "conservative_cb_exclusive": conservative_count,
        },
        "one_coordinate_sweep_calendar_evaluations": {
            "frequency_disjoint_coexistence": 4 * len(menu),
            "conservative_cb_exclusive": 4 * conservative_count,
        },
        "registered_resource_reclaim_cells": branch_count,
        "illustrative_frontier_labels": [label for label, _ in frontier],
        "interpretation": {
            "established": "The protocol removes the undefined single-static objective by preregistering pointwise comparison against a development-only static Pareto frontier with four-phase lead semantics.",
            "not_established": "The successor evaluator, random-tape split, static frontier, any controller, and every business result remain unexecuted; naive replay cost and reclaim closure are evidenced separately.",
            "next_step": "Build and validate a factorized/shared static evaluator, or freeze a separately bounded strongest-found static search with challenger uncertainty.",
        },
        **protocol["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        preflight_summary(load_protocol(args.protocol)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
