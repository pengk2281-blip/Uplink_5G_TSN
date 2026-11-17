from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_tdd_adaptation_diagnostic_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def expand_slots(slots: list[str], special: dict[str, int]) -> list[str]:
    expanded: list[str] = []
    for slot in slots:
        if slot == "D":
            expanded.extend(["D"] * 14)
        elif slot == "U":
            expanded.extend(["U"] * 14)
        elif slot == "S":
            expanded.extend(["D"] * special["downlink_symbols"])
            expanded.extend(["G"] * special["guard_symbols"])
            expanded.extend(["U"] * special["uplink_symbols"])
        else:
            raise ValueError(f"unknown slot type: {slot}")
    return expanded


def period_ul_symbols(symbols: list[str], symbols_per_period: int = 28) -> list[int]:
    assert len(symbols) % symbols_per_period == 0
    return [
        sum(symbol == "U" for symbol in symbols[start : start + symbols_per_period])
        for start in range(0, len(symbols), symbols_per_period)
    ]


def max_no_ul_ticks(slots: list[str], special: dict[str, int], symbol_ticks: list[int]) -> int:
    labels = expand_slots(slots, special)
    durations = symbol_ticks * len(slots)
    assert len(labels) == len(durations)
    doubled_labels = labels + labels
    doubled_durations = durations + durations
    longest = current = 0
    for label, duration in zip(doubled_labels, doubled_durations):
        if label == "U":
            current = 0
        else:
            current += duration
            longest = max(longest, current)
    return min(longest, sum(durations))


def radio_tb_upper(uplink_symbols: int, contract: dict) -> int:
    cap = contract["capacity_parameters"]
    lanes_by_geometry = 4 * (uplink_symbols // 2)
    lanes_by_scalar = (
        cap["controlled_rbs"] * uplink_symbols
        - cap["minimum_positive_cb_prb_symbols_per_ul_capable_slow_period"]
    ) // cap["data_tb_prb_symbols"]
    return max(0, min(lanes_by_geometry, lanes_by_scalar))


def diagnostic_summary(contract: dict | None = None) -> dict:
    contract = contract or load_contract()
    grid = contract["time_grid"]
    source = contract["source_pattern"]
    adapted = contract["industrial_adaptation_candidate"]
    source_symbols = expand_slots(source["slots"], source["special_slot"])
    adapted_symbols = expand_slots(adapted["slots"], adapted["special_slot"])
    # DDDSU spans 2.5 ms.  Repeat it to the 5 ms least-common horizon before
    # comparing against the registered 1 ms slow periods.
    source_ul_by_ms = period_ul_symbols(source_symbols * 2)
    adapted_ul_by_ms = period_ul_symbols(adapted_symbols)
    source_gap_ticks = max_no_ul_ticks(
        source["slots"], source["special_slot"], grid["normal_cp_symbol_ticks"]
    )
    adapted_gap_ticks = max_no_ul_ticks(
        adapted["slots"], adapted["special_slot"], grid["normal_cp_symbol_ticks"]
    )
    ticks_per_ms = grid["ticks_per_ms"]
    source_caps = [radio_tb_upper(value, contract) if value else 0 for value in source_ul_by_ms]
    adapted_cap = radio_tb_upper(adapted_ul_by_ms[0], contract)
    controls = {
        "source_pattern_exactly_five_slots": len(source_symbols) == 70,
        "source_pattern_has_ul_empty_slow_periods": 0 in source_ul_by_ms,
        "source_pattern_exceeds_one_ms_phase_blind_wait": source_gap_ticks > ticks_per_ms,
        "adapted_pattern_has_ul_every_slow_period": adapted_ul_by_ms == [16],
        "adaptation_is_not_claimed_as_rel20_default": adapted["status"]
        == "explicit_source_informed_research_choice_not_rel20_default",
        "no_scientific_controller_execution": all(
            value == 0 for value in contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "SOURCE_DDDSU_NOT_DIRECTLY_ADMISSIBLE__SU_RESEARCH_ADAPTATION_CONDITIONALLY_READY",
        "controls": controls,
        "source_dddsu": {
            "uplink_symbols_by_aligned_1ms_period": source_ul_by_ms,
            "necessary_radio_tb_upper_by_aligned_1ms_period": source_caps,
            "maximum_no_uplink_ticks": source_gap_ticks,
            "maximum_no_uplink_ms": source_gap_ticks / ticks_per_ms,
            "average_uplink_symbols_per_ms": sum(source_ul_by_ms) / len(source_ul_by_ms),
            "average_necessary_radio_tb_upper_per_ms": sum(source_caps) / len(source_caps),
            "direct_reuse_decision": "reject_as_primary_mixed_flow_pattern",
            "reason": "It contains UL-empty 1 ms periods and a no-UL gap longer than the registered 1 ms deadline even before response, decoding, forwarding, and CQF.",
        },
        "adapted_su": {
            "uplink_symbols_per_ms": adapted_ul_by_ms[0],
            "necessary_radio_tb_upper_per_ms": adapted_cap,
            "maximum_no_uplink_ticks": adapted_gap_ticks,
            "maximum_no_uplink_ms": adapted_gap_ticks / ticks_per_ms,
            "role": "primary timing candidate for the next protocol, explicitly as a research adaptation",
            "remaining_blocker": contract["open_items"]["cb_response_delay"],
        },
        "decision": {
            "formal_e1_execution_authorized": False,
            "next_step": "Freeze the SU timing candidate, one-period configuration lead, objective and protection semantics in an E1 successor protocol; first close a finite CB-response timing coordinate and data-error sensitivity before business execution.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(diagnostic_summary(load_contract(args.contract)), ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
