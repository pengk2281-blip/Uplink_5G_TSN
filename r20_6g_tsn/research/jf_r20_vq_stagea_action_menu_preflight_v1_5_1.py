"""Target-blind action-menu scale audit for Stage A v1.5.1.

This module enumerates structural packing representatives and counts every
feasible P/E/R quota allocation under the frozen shared resource ledger.  It
does not evaluate a traffic trace, objective, controller, or optimizer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Tuple

from r20_6g_tsn.research.jf_r20_vq_stagea_factorized_v1_1 import (
    PackingOutcome,
    earliest_eligible_window,
    packing_outcome,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_preflight_v1_1 import (
    load_contract as load_adapter_contract,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import (
    load_contract as load_service_contract,
)


@dataclass(frozen=True)
class MenuScale:
    legal_placements: int
    packing_representatives: int
    complete_action_effect_classes: int
    four_phase_calendars: int
    min_quota_allocations_per_packing: int
    max_quota_allocations_per_packing: int


def packing_representatives(adapter: Dict[str, Any]) -> Tuple[PackingOutcome, ...]:
    """Keep minimum-cost representatives for identical observable effects."""

    resource = adapter["resource_adapter"]
    symbol_count = adapter["time_adapter"]["rel19_symbols_per_slot"]
    max_rbs = resource["data_lanes_per_window"] * resource["data_unit"]["rb"]
    max_budget = resource["fully_data_occupied_prb_symbols_per_ms"]
    representatives: Dict[Tuple[int, int, Tuple[int, ...]], PackingOutcome] = {}
    for n_rb in resource["contention_time_frequency_unit"]["rb_options"]:
        for n_symbols in range(1, symbol_count + 1):
            for g in range(1, max_rbs // n_rb + 1):
                if n_rb * n_symbols * g > max_budget:
                    continue
                for slot in (0, 1):
                    for start_symbol in range(symbol_count - n_symbols + 1):
                        outcome = packing_outcome(
                            adapter, n_rb, n_symbols, g, slot, start_symbol
                        )
                        key = (outcome.g, outcome.cb_end_tick, outcome.data_lanes_after_cb)
                        incumbent = representatives.get(key)
                        if incumbent is None or outcome.scalar_cost < incumbent.scalar_cost:
                            representatives[key] = outcome
    return tuple(
        sorted(
            representatives.values(),
            key=lambda row: (
                row.g,
                row.cb_end_tick,
                row.data_lanes_after_cb,
                row.scalar_cost,
            ),
        )
    )


def quota_allocation_count(
    lanes: Tuple[int, int], cb_cost: int, service: Dict[str, Any]
) -> int:
    """Count all two-window nonnegative integer P/E/R allocations."""

    resource = service["resource_and_packing"]
    remaining_units = (
        resource["period_budget_prb_symbols"] - cb_cost
    ) // resource["data_tb_prb_symbols"]
    if remaining_units < 0:
        return 0
    count = 0
    for first_total in range(lanes[0] + 1):
        first_compositions = math.comb(first_total + 2, 2)
        for second_total in range(lanes[1] + 1):
            if first_total + second_total > remaining_units:
                continue
            count += first_compositions * math.comb(second_total + 2, 2)
    return count


def delay_equivalent_representatives(
    adapter: Dict[str, Any], response_delay_ticks: int
) -> Tuple[PackingOutcome, ...]:
    """Collapse exact CB ends only when they induce the same service window."""

    if response_delay_ticks < 0:
        raise ValueError("response delay cannot be negative")
    rows = packing_representatives(adapter)
    ticks_per_ms = adapter["time_adapter"]["ticks_per_ms"]
    max_ready = max(row.cb_end_tick for row in rows) + response_delay_ticks
    horizon_ms = math.ceil(max_ready / ticks_per_ms) + 1
    representatives: Dict[Tuple[int, int | None, Tuple[int, ...]], PackingOutcome] = {}
    for row in rows:
        first_window = earliest_eligible_window(
            adapter, row.cb_end_tick, response_delay_ticks, horizon_ms
        )
        key = (row.g, first_window, row.data_lanes_after_cb)
        incumbent = representatives.get(key)
        if incumbent is None or row.scalar_cost < incumbent.scalar_cost:
            representatives[key] = row
    return tuple(representatives.values())


def menu_scale(
    adapter: Dict[str, Any] | None = None,
    service: Dict[str, Any] | None = None,
) -> MenuScale:
    adapter = load_adapter_contract() if adapter is None else adapter
    service = load_service_contract() if service is None else service
    representatives = packing_representatives(adapter)
    quota_counts = tuple(
        quota_allocation_count(row.data_lanes_after_cb, row.scalar_cost, service)
        for row in representatives
    )
    complete = sum(quota_counts)
    resource = adapter["resource_adapter"]
    symbol_count = adapter["time_adapter"]["rel19_symbols_per_slot"]
    max_rbs = resource["data_lanes_per_window"] * resource["data_unit"]["rb"]
    max_budget = resource["fully_data_occupied_prb_symbols_per_ms"]
    legal = 0
    for n_rb in resource["contention_time_frequency_unit"]["rb_options"]:
        for n_symbols in range(1, symbol_count + 1):
            for g in range(1, max_rbs // n_rb + 1):
                if n_rb * n_symbols * g <= max_budget:
                    legal += 2 * (symbol_count - n_symbols + 1)
    return MenuScale(
        legal_placements=legal,
        packing_representatives=len(representatives),
        complete_action_effect_classes=complete,
        four_phase_calendars=complete**4,
        min_quota_allocations_per_packing=min(quota_counts),
        max_quota_allocations_per_packing=max(quota_counts),
    )


def preflight_summary() -> Dict[str, Any]:
    scale = menu_scale()
    adapter = load_adapter_contract()
    service = load_service_contract()
    technical_delay = 1000
    delay_rows = delay_equivalent_representatives(adapter, technical_delay)
    delay_actions = sum(
        quota_allocation_count(row.data_lanes_after_cb, row.scalar_cost, service)
        for row in delay_rows
    )
    delay_calendars = delay_actions**4
    return {
        "status": "PASS_TARGET_BLIND_ACTION_MENU_SCALE__REQUIRE_HEURISTIC_OPTIMIZER_CLOSURE",
        "scope": "one fixed response/configuration-delay coordinate and the registered shared-signature branch",
        "legal_placements": scale.legal_placements,
        "nondominated_packing_representatives": scale.packing_representatives,
        "complete_action_effect_classes": scale.complete_action_effect_classes,
        "four_phase_calendar_count": scale.four_phase_calendars,
        "four_phase_calendar_order": len(str(scale.four_phase_calendars)) - 1,
        "quota_allocations_per_packing_range": [
            scale.min_quota_allocations_per_packing,
            scale.max_quota_allocations_per_packing,
        ],
        "technical_delay_equivalence_example": {
            "response_delay_ticks": technical_delay,
            "qualification": "technical scale example only, not a business default",
            "packing_representatives": len(delay_rows),
            "complete_action_effect_classes": delay_actions,
            "four_phase_calendar_count": delay_calendars,
            "four_phase_calendar_order": len(str(delay_calendars)) - 1,
        },
        "dominance_rule": "retain minimum scalar cost only for identical (g, CB end tick, remaining lane vector)",
        "scientific_implication": "complete action construction is finite, but exhaustive four-phase static-calendar optimization is not a credible default; freeze a target-blind heuristic, budget, restarts and challenger audit, and do not claim global static optimality",
        "formal_business_evaluation_authorized": False,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "optimizer_constructions": 0,
        "training_updates": 0,
        "confirmation_accesses": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    del argv
    print(json.dumps(preflight_summary(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
