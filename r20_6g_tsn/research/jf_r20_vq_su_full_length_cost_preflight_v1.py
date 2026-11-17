"""Target-blind full-length cost calibration for bounded static search."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_full_length_cost_preflight_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _balanced(actions: Sequence[A.SuAggregateAction]) -> A.SuAggregateAction:
    return min(
        actions,
        key=lambda action: (
            max(action.budgets) - min(action.budgets),
            sum(abs(action.budgets[index] - action.budgets[(index + 1) % 3]) for index in range(3)),
            action.budgets,
            action.n_rb,
        ),
    )


def target_blind_anchors(service: Dict[str, Any]) -> Tuple[A.SuAggregateAction, ...]:
    representatives: Dict[Tuple[Any, ...], A.SuAggregateAction] = {}
    for action in A.enumerate_actions(service):
        signature = C.transition_effect_signature(action, service)
        representatives.setdefault(signature, action)
    actions = tuple(representatives.values())
    by_caps: Dict[Tuple[int, ...], List[A.SuAggregateAction]] = defaultdict(list)
    by_g: Dict[int, List[A.SuAggregateAction]] = defaultdict(list)
    for action in actions:
        caps = K.lane_caps(A._geometry_probe(action, 2208), service)
        by_caps[caps].append(action)
        by_g[action.g].append(action)

    selected: List[A.SuAggregateAction] = []
    for cap_actions in by_caps.values():
        g_values = sorted({action.g for action in cap_actions})
        median_g = g_values[(len(g_values) - 1) // 2]
        selected.append(_balanced([action for action in cap_actions if action.g == median_g]))

    for g in (min(by_g), max(by_g)):
        selected.append(_balanced(by_g[g]))
        totals = sorted({sum(action.budgets) for action in by_g[g]})
        for total in (totals[0], totals[-1]):
            for budgets in ((total, 0, 0), (0, total, 0), (0, 0, total)):
                matches = [action for action in by_g[g] if action.budgets == budgets]
                if matches:
                    selected.append(min(matches, key=lambda action: action.n_rb))

    deduplicated: Dict[Tuple[Any, ...], A.SuAggregateAction] = {}
    for action in selected:
        deduplicated.setdefault(C.transition_effect_signature(action, service), action)
    return tuple(deduplicated.values())


def run_preflight(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    fixture = contract["technical_fixture"]
    specs = C.technical_specs(fixture["arrival_periods"], fixture)
    periods = fixture["arrival_periods"] + fixture["drain_periods"]
    cells: Dict[str, Any] = {}
    replay_count = 0
    for branch in ("frequency_disjoint_coexistence", "conservative_cb_exclusive"):
        service = F._service_contract(branch)
        anchors = target_blind_anchors(service)
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            key = f"{branch}__{reclaim_mode}"
            rows: List[Dict[str, Any]] = []
            for outcome_name, outcomes in (
                ("all_success", C.TargetBlindTechnicalOutcomes()),
                ("retry", F.RetryTechnicalOutcomes()),
            ):
                for action in anchors:
                    started = time.perf_counter()
                    result = F.simulate_episode_indexed(
                        specs,
                        (action,) * periods,
                        outcomes,
                        response_delay_ticks=2208,
                        service_contract=service,
                        reclaim_mode=reclaim_mode,
                    )
                    elapsed = time.perf_counter() - started
                    replay_count += 1
                    rows.append(
                        {
                            "outcome": outcome_name,
                            "action": asdict(action),
                            "effect_signature": repr(
                                C.transition_effect_signature(action, service)
                            ),
                            "elapsed_seconds": elapsed,
                            "checksum": len(result.access_log)
                            + len(result.data_log)
                            + len(result.cqf_records),
                        }
                    )
            maximum = max(row["elapsed_seconds"] for row in rows)
            wall = contract["decision"][
                "wall_clock_cap_seconds_per_resource_reclaim_cell"
            ]
            safety = contract["decision"]["runtime_safety_factor"]
            cells[key] = {
                "anchor_count": len(anchors),
                "rows": rows,
                "maximum_full_length_replay_seconds": maximum,
                "runtime_safety_factor": safety,
                "safe_candidate_tape_replay_cap": math.floor(wall / (safety * maximum)),
                "projected_complete_effect_scan_seconds": maximum
                * len(
                    {
                        C.transition_effect_signature(action, service)
                        for action in A.enumerate_actions(service)
                    }
                ),
            }
    controls = {
        "registered_replay_count": replay_count
        == contract["execution_bounds"]["technical_full_length_replays"],
        "all_cells_have_positive_bounded_budget": all(
            cell["safe_candidate_tape_replay_cap"] > 0 for cell in cells.values()
        ),
        "technical_fixture_only": contract["execution_bounds"]["business_traffic_samples"] == 0,
        "no_business_controller_or_training": all(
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
    return {
        "status": "PASS_FULL_LENGTH_COST_CALIBRATION__FREEZE_BOUNDED_STATIC_PROTOCOL",
        "controls": controls,
        "cells": cells,
        "decision": {
            "meaning": "Full exact effect-class enumeration remains outside the cap, but every cell now has a measured and safety-adjusted candidate-tape replay budget for a bounded strongest-found static protocol.",
            "not_a_scientific_result": "Runtime calibration does not establish business value, Pareto shape, VQ usefulness, or RL necessity.",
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
