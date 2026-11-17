"""Target-blind structural preflight for JF-R20-VQ E1-A Stage A v1.1.

This module checks that the adapter coordinates are finite and internally
consistent.  It does not evaluate a controller, compute a business gain, build
an optimizer, or authorize training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = PACKAGE_ROOT / "configs" / "jf_r20_vq_adapter_contract_v1_1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def validate_contract(contract: Dict[str, Any]) -> Tuple[str, ...]:
    checks: List[str] = []
    time = contract["time_adapter"]
    resource = contract["resource_adapter"]
    traffic = contract["traffic_message_adapter"]
    tsn = contract["tsn_adapter"]

    ticks_per_ms = time["ticks_per_ms"]
    assert ticks_per_ms == 2 * time["rel19_slot_ticks"]
    checks.append("one_ms_equals_two_rel19_slots")

    symbol = time["normal_cp_symbol_ticks"]
    assert symbol["first_symbol"] + 13 * symbol["other_symbols"] == time["rel19_slot_ticks"]
    checks.append("normal_cp_symbols_sum_to_slot")

    for start, end in time["retained_data_windows_each_ms"]:
        assert 0 <= start < end <= ticks_per_ms
        assert end - start == 2 * symbol["other_symbols"]
    checks.append("retained_windows_are_two_symbol_intervals")

    assert ticks_per_ms % time["cqf_cycle_ticks"] == 0
    checks.append("cqf_cycle_has_integer_count_per_ms")

    data = resource["data_unit"]
    assert data["prb_symbols"] == data["rb"] * data["symbols"]
    assert data["useful_fragment_bytes"] == data["tb_bytes"] - 12
    assert resource["fully_data_occupied_prb_symbols_per_window"] == (
        resource["data_lanes_per_window"] * data["prb_symbols"]
    )
    assert resource["fully_data_occupied_prb_symbols_per_ms"] == (
        resource["data_windows_per_ms"]
        * resource["fully_data_occupied_prb_symbols_per_window"]
    )
    checks.append("data_resource_and_payload_ledger_closes")

    choice = resource["choice_separation"]
    assert choice["resource_cost"] == "g*c_cb, not q*c_cb"
    checks.append("time_frequency_units_and_signatures_are_separate")

    assert traffic["wireless_tb_demand"] == "k_c=ceil(b_c/31)"
    checks.append("payload_drives_wireless_tb_count")

    assert tsn["cycle_ticks"] == time["cqf_cycle_ticks"]
    assert tsn["cycle_bit_budget"] == tsn["link_rate_mbps"] * 1000 * tsn["cycle_us"] // 1000
    assert tsn["hop_count_classes"] == list(range(1, 7))
    checks.append("tsn_cycle_capacity_and_hops_close")

    assert contract["stage_a_bounds"]["training_updates"] == 0
    assert contract["stage_a_bounds"]["optimizer_constructions"] == 0
    checks.append("stage_a_has_no_learning_or_optimizer")
    return tuple(checks)


def cb_cost_classes(contract: Dict[str, Any]) -> Tuple[int, ...]:
    """Necessary scalar cost classes before exact RB-symbol packing.

    The count deliberately uses g*c_cb.  Signature choices never enter this
    resource calculation.
    """

    resource = contract["resource_adapter"]
    max_rbs = resource["data_lanes_per_window"] * resource["data_unit"]["rb"]
    max_budget = resource["fully_data_occupied_prb_symbols_per_ms"]
    rb_options = resource["contention_time_frequency_unit"]["rb_options"]
    symbol_count = contract["time_adapter"]["rel19_symbols_per_slot"]
    costs = {
        n_rb * n_symbol * g
        for n_rb in rb_options
        for n_symbol in range(1, symbol_count + 1)
        for g in range(1, max_rbs // n_rb + 1)
        if n_rb * n_symbol * g <= max_budget
    }
    return tuple(sorted(costs))


def cb_shape_classes(contract: Dict[str, Any]) -> Tuple[Tuple[int, int, int, int], ...]:
    """Return (RB width, symbol length, TF-unit count, scalar cost) shapes.

    Equal scalar costs are not assumed to have equal rectangle-packing
    feasibility.  This is still only a finite upper representation; placement
    offsets are handled by the later exact packer.
    """

    resource = contract["resource_adapter"]
    max_rbs = resource["data_lanes_per_window"] * resource["data_unit"]["rb"]
    max_budget = resource["fully_data_occupied_prb_symbols_per_ms"]
    rb_options = resource["contention_time_frequency_unit"]["rb_options"]
    symbol_count = contract["time_adapter"]["rel19_symbols_per_slot"]
    return tuple(
        (n_rb, n_symbol, g, n_rb * n_symbol * g)
        for n_rb in rb_options
        for n_symbol in range(1, symbol_count + 1)
        for g in range(1, max_rbs // n_rb + 1)
        if n_rb * n_symbol * g <= max_budget
    )


def payload_classes(deadline_ms: int, useful_bytes: int, windows_per_ms: int) -> Tuple[Tuple[int, int, int], ...]:
    """Return (TB count, lowest payload byte, highest payload byte)."""

    max_tbs = deadline_ms * windows_per_ms
    return tuple(
        (k, (k - 1) * useful_bytes + 1, k * useful_bytes)
        for k in range(1, max_tbs + 1)
    )


def strict_next_boundary(time: int, phase: int, cycle: int) -> int:
    """First CQF boundary strictly later than ``time``."""

    return phase + ((time - phase) // cycle + 1) * cycle


def data_entries_before_deadline(contract: Dict[str, Any], deadline_ms: int) -> Tuple[int, ...]:
    time = contract["time_adapter"]
    processing = time["retained_m0_processing_ticks"]
    deadline = deadline_ms * time["ticks_per_ms"]
    entries: List[int] = []
    for period in range(deadline_ms):
        base = period * time["ticks_per_ms"]
        for _, end in time["retained_data_windows_each_ms"]:
            entry = base + end + processing["decode"] + processing["radio_to_gateway_forward"]
            if entry < deadline:
                entries.append(entry)
    return tuple(entries)


def cqf_phase_equivalence_count(contract: Dict[str, Any], deadline_ms: int) -> int:
    """Count target-blind endpoint-feasibility signatures over all tick phases."""

    time = contract["time_adapter"]
    tsn = contract["tsn_adapter"]
    cycle = tsn["cycle_ticks"]
    deadline = deadline_ms * time["ticks_per_ms"]
    entries = data_entries_before_deadline(contract, deadline_ms)
    hops: Sequence[int] = tsn["hop_count_classes"]
    signatures = set()
    for phase in range(cycle):
        signature = tuple(
            strict_next_boundary(entry, phase, cycle) + hop * cycle <= deadline
            for entry in entries
            for hop in hops
        )
        signatures.add(signature)
    return len(signatures)


def structural_summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    checks = validate_contract(contract)
    resource = contract["resource_adapter"]
    useful = resource["data_unit"]["useful_fragment_bytes"]
    windows_per_ms = resource["data_windows_per_ms"]
    cost_count = len(cb_cost_classes(contract))
    shape_count = len(cb_shape_classes(contract))
    signature_modes = 2
    scenario_multiplier = 4  # two populations x two arrival families
    hop_count = len(contract["tsn_adapter"]["hop_count_classes"])

    by_class = []
    scalar_collapsed_total = 0
    shape_upper_total = 0
    for event in contract["traffic_message_adapter"]["event_classes_are_separate_scenarios"]:
        deadline = event["deadline_ms"]
        payload_count = len(payload_classes(deadline, useful, windows_per_ms))
        phase_count = cqf_phase_equivalence_count(contract, deadline)
        first_eligible_window_classes = windows_per_ms * deadline + 1
        scalar_collapsed = (
            scenario_multiplier
            * payload_count
            * hop_count
            * phase_count
            * cost_count
            * signature_modes
            * first_eligible_window_classes
        )
        shape_upper = scalar_collapsed // cost_count * shape_count
        scalar_collapsed_total += scalar_collapsed
        shape_upper_total += shape_upper
        by_class.append({
            "event_class": event["name"],
            "deadline_ms": deadline,
            "payload_classes": payload_count,
            "cqf_phase_equivalence_classes": phase_count,
            "first_eligible_window_classes": first_eligible_window_classes,
            "scalar_cost_collapsed_cartesian_cells": scalar_collapsed,
            "cb_shape_cartesian_upper_cells": shape_upper,
        })

    return {
        "status": "PASS_TARGET_BLIND_STRUCTURE_PREFLIGHT",
        "checks": list(checks),
        "cb_scalar_cost_classes_before_exact_packing": cost_count,
        "cb_rb_symbol_shapes_before_placement": shape_count,
        "signature_bounds": signature_modes,
        "hop_classes": hop_count,
        "event_summaries": by_class,
        "scalar_cost_collapsed_cartesian_cells": scalar_collapsed_total,
        "cb_shape_cartesian_upper_cells": shape_upper_total,
        "representation_decision": "factorized symbolic/interval evaluation plus exact rectangle-packing cache required; equal scalar cost alone is not an equivalence proof",
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(json.dumps(structural_summary(load_contract(args.contract)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
