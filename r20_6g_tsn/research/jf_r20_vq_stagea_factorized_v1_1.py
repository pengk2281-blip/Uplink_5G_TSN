"""Factorized structural core for JF-R20-VQ E1-A Stage A v1.1.

The core closes four target-blind mechanisms: exact Rel-19/20 timing,
RB-symbol packing of one configured contention occasion, causal access to later
data windows, and strict-boundary CQF forwarding.  It deliberately contains no
business objective, controller, optimizer, policy, or training code.

Frequency placement uses the four registered 12-RB data lanes.  For a given
contention occasion, ``g`` adjacent ``n_rb``-wide time-frequency units may be
placed at any integer RB offset inside the controlled 48-RB region; exhaustive
offset enumeration selects the placement preserving the most data lanes.  This
is an explicit best-packing structural branch, not a claim about an unspecified
deployment scheduler or guard-band requirement.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r20_6g_tsn.research.jf_r20_vq_stagea_preflight_v1_1 import (
    DEFAULT_CONTRACT,
    load_contract,
    strict_next_boundary,
    validate_contract,
)


@dataclass(frozen=True)
class SymbolInterval:
    global_symbol: int
    slot: int
    local_symbol: int
    start_tick: int
    end_tick: int


@dataclass(frozen=True)
class PackingOutcome:
    n_rb: int
    n_symbols: int
    g: int
    slot: int
    start_symbol: int
    scalar_cost: int
    cb_end_tick: int
    data_lanes_after_cb: Tuple[int, ...]
    best_frequency_offsets: Tuple[int, ...]


def symbol_intervals(contract: Dict[str, Any]) -> Tuple[SymbolInterval, ...]:
    time = contract["time_adapter"]
    first = time["normal_cp_symbol_ticks"]["first_symbol"]
    other = time["normal_cp_symbol_ticks"]["other_symbols"]
    symbols_per_slot = time["rel19_symbols_per_slot"]
    slot_ticks = time["rel19_slot_ticks"]
    result: List[SymbolInterval] = []
    for slot in range(time["ticks_per_ms"] // slot_ticks):
        cursor = slot * slot_ticks
        for local_symbol in range(symbols_per_slot):
            duration = first if local_symbol == 0 else other
            result.append(SymbolInterval(
                global_symbol=slot * symbols_per_slot + local_symbol,
                slot=slot,
                local_symbol=local_symbol,
                start_tick=cursor,
                end_tick=cursor + duration,
            ))
            cursor += duration
        assert cursor == (slot + 1) * slot_ticks
    return tuple(result)


def data_window_symbol_ranges(contract: Dict[str, Any]) -> Tuple[Tuple[int, int], ...]:
    """Return half-open global-symbol ranges for retained data windows."""

    intervals = symbol_intervals(contract)
    by_start = {symbol.start_tick: symbol.global_symbol for symbol in intervals}
    by_end = {symbol.end_tick: symbol.global_symbol + 1 for symbol in intervals}
    ranges = []
    for start, end in contract["time_adapter"]["retained_data_windows_each_ms"]:
        if start not in by_start or end not in by_end:
            raise ValueError(f"data window [{start}, {end}) is not symbol aligned")
        ranges.append((by_start[start], by_end[end]))
    return tuple(ranges)


def _overlap(left: Tuple[int, int], right: Tuple[int, int]) -> bool:
    return max(left[0], right[0]) < min(left[1], right[1])


def _available_fixed_lanes(carrier_rbs: int, lane_width: int, cb_start_rb: int, cb_width: int) -> int:
    cb = (cb_start_rb, cb_start_rb + cb_width)
    available = 0
    for lane_start in range(0, carrier_rbs, lane_width):
        lane = (lane_start, lane_start + lane_width)
        if not _overlap(lane, cb):
            available += 1
    return available


@lru_cache(maxsize=None)
def best_packing(
    n_rb: int,
    n_symbols: int,
    g: int,
    slot: int,
    start_symbol: int,
    carrier_rbs: int = 48,
    lane_width: int = 12,
    symbols_per_slot: int = 14,
    data_ranges: Tuple[Tuple[int, int], ...] = ((7, 9), (19, 21)),
) -> PackingOutcome:
    """Exhaustively place one contiguous-frequency CB occasion.

    ``start_symbol`` is local to ``slot``.  Signature multiplicity is absent by
    construction: signatures change collision choices, not occupied RB-symbols.
    """

    if n_rb not in (1, 2):
        raise ValueError("registered CB width must be 1 or 2 RB")
    if not (1 <= n_symbols <= symbols_per_slot):
        raise ValueError("invalid CB symbol length")
    if not (0 <= start_symbol <= symbols_per_slot - n_symbols):
        raise ValueError("CB rectangle crosses its slot")
    if slot not in (0, 1):
        raise ValueError("the registered 1 ms adapter contains two slots")
    if g < 1 or g * n_rb > carrier_rbs:
        raise ValueError("CB time-frequency units do not fit in controlled RBs")

    cb_symbol_range = (
        slot * symbols_per_slot + start_symbol,
        slot * symbols_per_slot + start_symbol + n_symbols,
    )
    cb_width = g * n_rb
    vectors: Dict[int, Tuple[int, ...]] = {}
    for rb_offset in range(carrier_rbs - cb_width + 1):
        blocked_value = _available_fixed_lanes(carrier_rbs, lane_width, rb_offset, cb_width)
        vectors[rb_offset] = tuple(
            blocked_value if _overlap(cb_symbol_range, data_range) else carrier_rbs // lane_width
            for data_range in data_ranges
        )
    best_score = max(sum(vector) for vector in vectors.values())
    best_offsets = tuple(offset for offset, vector in vectors.items() if sum(vector) == best_score)
    best_vector = vectors[best_offsets[0]]
    cb_end_global_symbol = cb_symbol_range[1] - 1
    # The default adapter has exact symbol boundaries; callers using another
    # contract should pass a derived data_ranges and use packing_outcome below.
    return PackingOutcome(
        n_rb=n_rb,
        n_symbols=n_symbols,
        g=g,
        slot=slot,
        start_symbol=start_symbol,
        scalar_cost=n_rb * n_symbols * g,
        cb_end_tick=cb_end_global_symbol,
        data_lanes_after_cb=best_vector,
        best_frequency_offsets=best_offsets,
    )


def packing_outcome(
    contract: Dict[str, Any],
    n_rb: int,
    n_symbols: int,
    g: int,
    slot: int,
    start_symbol: int,
) -> PackingOutcome:
    """Contract-aware wrapper that converts the CB end to exact ticks."""

    resource = contract["resource_adapter"]
    lane_width = resource["data_unit"]["rb"]
    carrier_rbs = resource["data_lanes_per_window"] * lane_width
    symbols_per_slot = contract["time_adapter"]["rel19_symbols_per_slot"]
    ranges = data_window_symbol_ranges(contract)
    raw = best_packing(
        n_rb,
        n_symbols,
        g,
        slot,
        start_symbol,
        carrier_rbs,
        lane_width,
        symbols_per_slot,
        ranges,
    )
    intervals = symbol_intervals(contract)
    end_index = slot * symbols_per_slot + start_symbol + n_symbols - 1
    return PackingOutcome(
        n_rb=raw.n_rb,
        n_symbols=raw.n_symbols,
        g=raw.g,
        slot=raw.slot,
        start_symbol=raw.start_symbol,
        scalar_cost=raw.scalar_cost,
        cb_end_tick=intervals[end_index].end_tick,
        data_lanes_after_cb=raw.data_lanes_after_cb,
        best_frequency_offsets=raw.best_frequency_offsets,
    )


def expected_shared_singletons(active_devices: int, g: int, p_det: float = 1.0) -> float:
    """Expected detected singletons for uniform choice across ``g`` TF units."""

    if active_devices < 0 or g < 0 or not 0.0 <= p_det <= 1.0:
        raise ValueError("invalid occupancy coordinate")
    if active_devices == 0 or g == 0:
        return 0.0
    return p_det * active_devices * ((g - 1) / g) ** (active_devices - 1)


def optimistic_collision_free_detections(active_devices: int, p_det: float = 1.0) -> float:
    if active_devices < 0 or not 0.0 <= p_det <= 1.0:
        raise ValueError("invalid detection coordinate")
    return p_det * active_devices


def repeated_data_windows(contract: Dict[str, Any], horizon_ms: int) -> Tuple[Tuple[int, int], ...]:
    ticks_per_ms = contract["time_adapter"]["ticks_per_ms"]
    base_windows = contract["time_adapter"]["retained_data_windows_each_ms"]
    return tuple(
        (period * ticks_per_ms + start, period * ticks_per_ms + end)
        for period in range(horizon_ms)
        for start, end in base_windows
    )


def earliest_eligible_window(
    contract: Dict[str, Any],
    cb_end_tick: int,
    response_delay_ticks: int,
    horizon_ms: int,
) -> int | None:
    """Index of first data window whose start is no earlier than readiness."""

    if response_delay_ticks < 0:
        raise ValueError("response delay cannot be negative")
    ready = cb_end_tick + response_delay_ticks
    for index, (start, _) in enumerate(repeated_data_windows(contract, horizon_ms)):
        if start >= ready:
            return index
    return None


def complete_message_gateway_entry(
    contract: Dict[str, Any],
    first_window_index: int,
    tb_demand: int,
    horizon_ms: int,
) -> int | None:
    """Gateway-entry tick after all TB fragments, one per window, complete."""

    if first_window_index < 0 or tb_demand < 1:
        raise ValueError("invalid completion coordinates")
    windows = repeated_data_windows(contract, horizon_ms)
    last_index = first_window_index + tb_demand - 1
    if last_index >= len(windows):
        return None
    processing = contract["time_adapter"]["retained_m0_processing_ticks"]
    return windows[last_index][1] + processing["decode"] + processing["radio_to_gateway_forward"]


def cqf_endpoint_completion(
    contract: Dict[str, Any], gateway_entry_tick: int, phase_tick: int, hops: int
) -> int:
    tsn = contract["tsn_adapter"]
    if hops not in tsn["hop_count_classes"]:
        raise ValueError("unregistered hop count")
    cycle = tsn["cycle_ticks"]
    if not 0 <= phase_tick < cycle:
        raise ValueError("phase must be within one CQF cycle")
    first_release = strict_next_boundary(gateway_entry_tick, phase_tick, cycle)
    return first_release + hops * cycle


def enumerate_packing_effect_classes(contract: Dict[str, Any]) -> Dict[str, Any]:
    """Enumerate legal placements and collapse only identical structural effects."""

    validate_contract(contract)
    resource = contract["resource_adapter"]
    max_rbs = resource["data_lanes_per_window"] * resource["data_unit"]["rb"]
    max_budget = resource["fully_data_occupied_prb_symbols_per_ms"]
    symbol_count = contract["time_adapter"]["rel19_symbols_per_slot"]
    effects: Dict[Tuple[int, int, Tuple[int, ...]], int] = {}
    g_aware_effects: Dict[Tuple[int, int, int, Tuple[int, ...]], int] = {}
    nondominated: Dict[Tuple[int, int, Tuple[int, ...]], PackingOutcome] = {}
    placements = 0
    for n_rb in resource["contention_time_frequency_unit"]["rb_options"]:
        for n_symbols in range(1, symbol_count + 1):
            for g in range(1, max_rbs // n_rb + 1):
                if n_rb * n_symbols * g > max_budget:
                    continue
                for slot in (0, 1):
                    for start_symbol in range(symbol_count - n_symbols + 1):
                        outcome = packing_outcome(
                            contract, n_rb, n_symbols, g, slot, start_symbol
                        )
                        key = (
                            outcome.scalar_cost,
                            outcome.cb_end_tick,
                            outcome.data_lanes_after_cb,
                        )
                        effects[key] = effects.get(key, 0) + 1
                        g_key = (
                            outcome.g,
                            outcome.scalar_cost,
                            outcome.cb_end_tick,
                            outcome.data_lanes_after_cb,
                        )
                        g_aware_effects[g_key] = g_aware_effects.get(g_key, 0) + 1
                        dominance_key = (
                            outcome.g,
                            outcome.cb_end_tick,
                            outcome.data_lanes_after_cb,
                        )
                        incumbent = nondominated.get(dominance_key)
                        if incumbent is None or outcome.scalar_cost < incumbent.scalar_cost:
                            nondominated[dominance_key] = outcome
                        placements += 1
    return {
        "legal_placement_shapes": placements,
        "packing_effect_classes": len(effects),
        "compression_ratio": placements / len(effects),
        "g_aware_packing_effect_classes": len(g_aware_effects),
        "nondominated_g_aware_packing_classes": len(nondominated),
        "nondominated_compression_ratio": placements / len(nondominated),
        "dominance_rule": "for identical (g, CB end tick, remaining data-lane vector), retain only minimum scalar cost",
    }


def structural_summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    packing = enumerate_packing_effect_classes(contract)
    first = packing_outcome(contract, 1, 2, 12, 0, 7)
    second = packing_outcome(contract, 2, 1, 12, 0, 7)
    geometry_counterexample = {
        "same_scalar_cost": first.scalar_cost == second.scalar_cost,
        "shape_a": asdict(first),
        "shape_b": asdict(second),
        "different_data_service": first.data_lanes_after_cb != second.data_lanes_after_cb,
    }
    assert geometry_counterexample["same_scalar_cost"]
    assert geometry_counterexample["different_data_service"]
    return {
        "status": "PASS_FACTORIZED_STRUCTURAL_CORE",
        "packing": packing,
        "geometry_counterexample": geometry_counterexample,
        "data_window_symbol_ranges": data_window_symbol_ranges(contract),
        "factor_keys": [
            "CB scalar cost",
            "CB exact end tick",
            "remaining data-lane vector",
            "causal first eligible data window",
            "complete-message TB demand",
            "CQF phase and hop class",
        ],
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
