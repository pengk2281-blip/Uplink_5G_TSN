"""Target-blind cost preflight for naive static-calendar replay."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_optimizer_cost_preflight_v1.json"


class TargetBlindTechnicalOutcomes:
    def access_unit(self, message_id: str, attempt: int, g: int) -> int:
        stable = sum((index + 1) * ord(char) for index, char in enumerate(message_id))
        return (stable + 17 * attempt) % g

    def detected(self, message_id: str, attempt: int) -> bool:
        return True

    def tb_success(self, message_id: str, fragment: int, attempt: int) -> bool:
        return True


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def technical_specs(arrival_periods: int, fixture: Dict[str, Any]) -> Tuple[K.MessageSpec, ...]:
    if arrival_periods < 1:
        raise ValueError("arrival_periods must be positive")
    ticks_per_period = 30720
    specs: List[K.MessageSpec] = []
    periodic = (
        ("A0", 2, 0),
        ("A1", 2, 1),
        ("B0", 4, 0),
        ("B1", 4, 2),
    )
    for class_id, period, phase in periodic:
        for release in range(phase, arrival_periods, period):
            generation = release * ticks_per_period
            specs.append(
                K.MessageSpec(
                    f"p:{class_id}:{release}",
                    class_id,
                    "periodic",
                    generation,
                    generation + ticks_per_period,
                    20,
                    1,
                )
            )
    event_classes = fixture["event_classes"]
    for period in range(arrival_periods):
        generation = period * ticks_per_period
        for event_index in range(fixture["events_per_arrival_period"]):
            event_class = event_classes[(period + event_index) % len(event_classes)]
            specs.append(
                K.MessageSpec(
                    f"e:{period}:{event_index}",
                    event_class["id"],
                    "event",
                    generation,
                    generation + event_class["deadline_periods"] * ticks_per_period,
                    fixture["event_payload_bytes"],
                    fixture["event_hop_count"],
                )
            )
    return tuple(specs)


def evenly_spaced_actions(
    menu: Sequence[A.SuAggregateAction], count: int
) -> Tuple[A.SuAggregateAction, ...]:
    if count < 2 or count > len(menu):
        raise ValueError("sample count must lie between two and the menu size")
    indices = tuple(round(index * (len(menu) - 1) / (count - 1)) for index in range(count))
    if len(set(indices)) != count:
        raise AssertionError("equally spaced action indices must be unique")
    return tuple(menu[index] for index in indices)


def transition_effect_signature(
    action: A.SuAggregateAction, service_contract: Dict[str, Any]
) -> Tuple[Any, ...]:
    """Fields that can affect the validated aggregate service transition."""

    return (
        action.g,
        action.budgets,
        K.lane_caps(A._geometry_probe(action, 2208), service_contract),
    )


def _service_contract(branch: str) -> Dict[str, Any]:
    service = K.load_contract()
    service = deepcopy(service)
    service["resource_ledger"]["implemented_s_residual_branch"] = branch
    return service


def _benchmark_cell(
    service: Dict[str, Any],
    reclaim_mode: str,
    horizons: Sequence[int],
    drain_periods: int,
    action_sample_count: int,
    fixture: Dict[str, Any],
) -> Dict[str, Any]:
    menu = A.enumerate_actions(service)
    effect_class_count = len(
        {transition_effect_signature(action, service) for action in menu}
    )
    actions = evenly_spaced_actions(menu, action_sample_count)
    outcomes = TargetBlindTechnicalOutcomes()
    warm_specs = technical_specs(horizons[0], fixture)
    A.simulate_episode(
        warm_specs,
        (actions[0],) * (horizons[0] + drain_periods),
        outcomes,
        response_delay_ticks=2208,
        service_contract=service,
        reclaim_mode=reclaim_mode,
    )
    timings: List[Dict[str, Any]] = []
    checksum = 0
    max_seconds_per_action_period = 0.0
    for horizon in horizons:
        specs = technical_specs(horizon, fixture)
        total_periods = horizon + drain_periods
        started = time.perf_counter()
        for action in actions:
            result = A.simulate_episode(
                specs,
                (action,) * total_periods,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            checksum += len(result.access_log) + len(result.data_log) + len(result.cqf_records)
        elapsed = time.perf_counter() - started
        rate = elapsed / (len(actions) * total_periods)
        max_seconds_per_action_period = max(max_seconds_per_action_period, rate)
        timings.append(
            {
                "arrival_periods": horizon,
                "total_periods": total_periods,
                "message_count": len(specs),
                "sampled_actions": len(actions),
                "elapsed_seconds": elapsed,
                "seconds_per_action_period": rate,
            }
        )
    formal_periods = 1005
    s0_count = len(menu)
    s0_seconds = max_seconds_per_action_period * s0_count * formal_periods
    return {
        "action_count": s0_count,
        "transition_effect_class_count": effect_class_count,
        "effect_class_compression_ratio": s0_count / effect_class_count,
        "sampled_action_count": len(actions),
        "timings": timings,
        "max_seconds_per_action_period": max_seconds_per_action_period,
        "projected_single_tape_s0_seconds": s0_seconds,
        "projected_single_tape_s1_one_sweep_seconds": 4 * s0_seconds,
        "checksum": checksum,
    }


def run_preflight(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    horizons = contract["technical_fixture"]["arrival_period_horizons"]
    drain = contract["technical_fixture"]["drain_periods"]
    sample_count = contract["sampling"]["actions_per_cell"]
    cells: Dict[str, Any] = {}
    for branch in (
        "frequency_disjoint_coexistence",
        "conservative_cb_exclusive",
    ):
        service = _service_contract(branch)
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            key = f"{branch}__{reclaim_mode}"
            cells[key] = _benchmark_cell(
                service,
                reclaim_mode,
                horizons,
                drain,
                sample_count,
                contract["technical_fixture"],
            )
    cap = contract["decision"]["wall_clock_cap_seconds"]
    stopped = any(
        cell["projected_single_tape_s0_seconds"] > cap for cell in cells.values()
    )
    controls = {
        "all_four_resource_reclaim_cells_timed": len(cells) == 4,
        "registered_horizons_used": all(
            [row["arrival_periods"] for row in cell["timings"]] == horizons
            for cell in cells.values()
        ),
        "sample_actions_are_target_blind_and_fixed": all(
            cell["sampled_action_count"] == sample_count for cell in cells.values()
        ),
        "technical_fixture_only": contract["execution_bounds"]["business_traffic_samples"] == 0,
        "no_business_or_controller_execution": all(
            contract["execution_bounds"][key] == 0
            for key in (
                "business_objectives_evaluated",
                "controllers_evaluated",
                "optimizer_constructions",
                "training_updates",
                "confirmation_accesses",
            )
        ),
    }
    assert all(controls.values())
    status = (
        "STOP_NAIVE_FULL_CALENDAR_REPLAY__REQUIRE_FACTORIZED_STATIC_EVALUATOR"
        if stopped
        else "PASS_NAIVE_REPLAY_COST_SCREEN__REQUIRE_BOUNDED_FULL_LENGTH_PILOT"
    )
    return {
        "status": status,
        "controls": controls,
        "cells": cells,
        "wall_clock_cap_seconds": cap,
        "decision": {
            "naive_replay_stopped": stopped,
            "meaning": (
                "The linear single-tape S0 projection already exceeds the registered cap; do not construct the business frontier with per-calendar full replay."
                if stopped
                else "The diagnostic projection is within cap; one bounded full-length target-blind pilot is still required before budgets freeze."
            ),
            "not_a_scientific_result": "Timing does not establish business value, Pareto shape, VQ usefulness, or RL necessity.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        run_preflight(load_contract(args.contract)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
