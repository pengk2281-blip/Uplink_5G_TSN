"""Target-blind structural preflight for the bounded static protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_bounded_static_protocol_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def effect_representatives(service: Dict[str, Any]) -> Tuple[A.SuAggregateAction, ...]:
    representatives: Dict[Tuple[Any, ...], A.SuAggregateAction] = {}
    for action in A.enumerate_actions(service):
        signature = C.transition_effect_signature(action, service)
        representatives.setdefault(signature, action)
    return tuple(
        representatives[key]
        for key in sorted(representatives, key=repr)
    )


def _balanced(actions: Sequence[A.SuAggregateAction]) -> A.SuAggregateAction:
    return min(
        actions,
        key=lambda action: (
            max(action.budgets) - min(action.budgets),
            action.budgets,
            action.n_rb,
        ),
    )


def primary_seed_actions(service: Dict[str, Any]) -> Tuple[A.SuAggregateAction, ...]:
    representatives = effect_representatives(service)
    families: Dict[Tuple[Any, ...], List[A.SuAggregateAction]] = defaultdict(list)
    for action in representatives:
        family = (
            action.g,
            K.lane_caps(A._geometry_probe(action, 2208), service),
        )
        families[family].append(action)
    selected = [_balanced(actions) for actions in families.values()]
    for g in (min(action.g for action in representatives), max(action.g for action in representatives)):
        at_g = [action for action in representatives if action.g == g]
        totals = sorted({sum(action.budgets) for action in at_g})
        for total in (totals[0], totals[-1]):
            for budgets in ((total, 0, 0), (0, total, 0), (0, 0, total)):
                matches = [action for action in at_g if action.budgets == budgets]
                if matches:
                    selected.append(matches[0])
    unique = {
        C.transition_effect_signature(action, service): action for action in selected
    }
    return tuple(unique[key] for key in sorted(unique, key=repr))


def challenger_calendars(
    service: Dict[str, Any],
    branch: str,
    reclaim_mode: str,
    count: int,
    protocol_id: str,
) -> Tuple[Tuple[A.SuAggregateAction, ...], ...]:
    representatives = effect_representatives(service)
    calendars: List[Tuple[A.SuAggregateAction, ...]] = []
    seen = set()
    counter = 0
    while len(calendars) < count:
        indices = []
        for phase in range(4):
            payload = f"{protocol_id}|{branch}|{reclaim_mode}|{counter}|{phase}".encode()
            index = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % len(
                representatives
            )
            indices.append(index)
        signature = tuple(indices)
        counter += 1
        if signature in seen:
            continue
        seen.add(signature)
        calendars.append(tuple(representatives[index] for index in indices))
    return tuple(calendars)


def preflight_summary(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    preview_each_cell = contract["execution_bounds"]["technical_generator_previews"] // 4
    cells: Dict[str, Any] = {}
    for branch in ("frequency_disjoint_coexistence", "conservative_cb_exclusive"):
        service = F._service_contract(branch)
        representatives = effect_representatives(service)
        seeds = primary_seed_actions(service)
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            calendars = challenger_calendars(
                service,
                branch,
                reclaim_mode,
                preview_each_cell,
                contract["id"],
            )
            key = f"{branch}__{reclaim_mode}"
            cells[key] = {
                "effect_representative_count": len(representatives),
                "primary_seed_action_count": len(seeds),
                "primary_seed_actions": [asdict(action) for action in seeds],
                "challenger_preview_count": len(calendars),
                "challenger_preview": [
                    [asdict(action) for action in calendar] for calendar in calendars
                ],
                "challenger_preview_unique": len(
                    {
                        tuple(
                            C.transition_effect_signature(action, service)
                            for action in calendar
                        )
                        for calendar in calendars
                    }
                )
                == len(calendars),
            }
    budget = contract["budget"]
    controls = {
        "common_budget_is_minimum_calibrated_cap": budget[
            "common_candidate_tape_replay_cap_per_cell"
        ]
        == min(1243, 1220, 1252, 1191),
        "budget_halves_sum_to_common_cap": budget["primary_replays"]
        + budget["independent_challenger_replays"]
        == budget["common_candidate_tape_replay_cap_per_cell"],
        "challenger_subbudgets_sum": contract["independent_challenger"][
            "seed_replays"
        ]
        + contract["independent_challenger"]["local_replays"]
        == budget["independent_challenger_replays"],
        "all_challenger_previews_unique": all(
            cell["challenger_preview_unique"] for cell in cells.values()
        ),
        "registered_preview_count": 4 * preview_each_cell
        == contract["execution_bounds"]["technical_generator_previews"],
        "business_execution_closed": all(
            contract["execution_bounds"][key] == 0
            for key in (
                "business_traffic_samples",
                "business_objectives_evaluated",
                "static_calendars_evaluated",
                "controllers_evaluated",
                "training_updates",
                "confirmation_accesses",
            )
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_BOUNDED_STATIC_PROTOCOL_STRUCTURE__REQUIRE_TAPE_AND_ARCHIVE_PREFLIGHT",
        "controls": controls,
        "cells": cells,
        "decision": {
            "meaning": "The common replay budget, structural seed bank, independent challenger stream, and uncertainty guard are frozen without reading a business endpoint.",
            "not_a_scientific_result": "No static calendar, controller, business objective, VQ method, or RL method was evaluated.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        preflight_summary(load_contract(args.contract)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
