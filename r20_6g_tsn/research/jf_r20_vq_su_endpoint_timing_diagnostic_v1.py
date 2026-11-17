from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_endpoint_timing_diagnostic_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def strict_next_boundary(tick: int, phase: int, cycle: int) -> int:
    return phase + ((tick - phase) // cycle + 1) * cycle


def u_slot_windows(contract: dict, horizon_ticks: int) -> list[tuple[int, int]]:
    grid = contract["time_grid"]
    repeat = contract["su_pattern"]["repeat_ticks"]
    symbol_ticks = grid["normal_cp_symbol_ticks"]
    windows: list[tuple[int, int]] = []
    period_start = 0
    while period_start < horizon_ticks:
        u_slot_start = period_start + grid["ticks_per_slot"]
        starts: list[int] = []
        cursor = u_slot_start
        for duration in symbol_ticks:
            starts.append(cursor)
            cursor += duration
        for index in range(len(symbol_ticks) - 1):
            windows.append(
                (starts[index], starts[index] + symbol_ticks[index] + symbol_ticks[index + 1])
            )
        period_start += repeat
    return windows


def earliest_delivery(delay_ticks: int, hops: int, contract: dict) -> dict | None:
    timing = contract["endpoint_grid"]
    grid = contract["time_grid"]
    processing = contract["retained_processing_ticks"]
    eligible = contract["su_pattern"]["first_period_cb_end_tick"] + delay_ticks
    horizon = timing["response_delay_ticks"]["maximum"] + max(
        int(value * grid["ticks_per_ms"]) for value in timing["deadlines_ms"]
    )
    for start, end in u_slot_windows(contract, horizon):
        if start < eligible:
            continue
        entry = end + processing["decode"] + processing["radio_to_gateway_forward"]
        first_boundary = strict_next_boundary(
            entry, grid["cqf_phase_ticks"], grid["cqf_cycle_ticks"]
        )
        delivery = first_boundary + hops * grid["cqf_cycle_ticks"]
        return {
            "data_start_tick": start,
            "data_end_tick": end,
            "gateway_entry_tick": entry,
            "first_cqf_boundary_tick": first_boundary,
            "delivery_tick": delivery,
        }
    return None


def maximum_feasible_delay(deadline_ticks: int, hops: int, contract: dict) -> int | None:
    bounds = contract["endpoint_grid"]["response_delay_ticks"]
    grid = contract["time_grid"]
    processing = contract["retained_processing_ticks"]
    cb_end = contract["su_pattern"]["first_period_cb_end_tick"]
    latest: int | None = None
    for start, end in u_slot_windows(contract, deadline_ticks):
        entry = end + processing["decode"] + processing["radio_to_gateway_forward"]
        first_boundary = strict_next_boundary(
            entry, grid["cqf_phase_ticks"], grid["cqf_cycle_ticks"]
        )
        delivery = first_boundary + hops * grid["cqf_cycle_ticks"]
        delay = min(bounds["maximum"], start - cb_end)
        if delivery <= deadline_ticks and delay >= bounds["minimum"]:
            latest = delay
    return latest


def diagnostic_summary(contract: dict | None = None) -> dict:
    contract = contract or load_contract()
    ticks_per_ms = contract["time_grid"]["ticks_per_ms"]
    rows = []
    for deadline_ms in contract["endpoint_grid"]["deadlines_ms"]:
        deadline_ticks = int(deadline_ms * ticks_per_ms)
        for hops in contract["endpoint_grid"]["hop_counts"]:
            maximum = maximum_feasible_delay(deadline_ticks, hops, contract)
            first = earliest_delivery(
                contract["endpoint_grid"]["response_delay_ticks"]["minimum"],
                hops,
                contract,
            )
            rows.append(
                {
                    "deadline_ms": deadline_ms,
                    "hop_count": hops,
                    "minimum_positive_delay_delivery_tick": first["delivery_tick"] if first else None,
                    "minimum_positive_delay_feasible": bool(
                        first and first["delivery_tick"] <= deadline_ticks
                    ),
                    "maximum_feasible_response_delay_ticks": maximum,
                    "maximum_feasible_response_delay_ms": (
                        maximum / ticks_per_ms if maximum is not None else None
                    ),
                }
            )
    one_ms = [row for row in rows if row["deadline_ms"] == 1]
    controls = {
        "response_delay_is_strictly_positive": contract["endpoint_grid"][
            "response_delay_ticks"
        ]["minimum"]
        == 1,
        "one_ms_has_at_least_one_causal_cell": any(
            row["minimum_positive_delay_feasible"] for row in one_ms
        ),
        "one_ms_is_not_feasible_for_every_hop": not all(
            row["minimum_positive_delay_feasible"] for row in one_ms
        ),
        "no_scientific_controller_execution": all(
            value == 0 for value in contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "NONZERO_CAUSAL_SU_TIMING_REGION_EXISTS__RESPONSE_VALUE_AND_ERROR_MODEL_STILL_UNCLOSED",
        "controls": controls,
        "endpoint_rows": rows,
        "interpretation": {
            "established": "Under optimistic first-attempt success and no congestion, the SU adaptation has a strictly positive CB-response-delay interval for at least one registered deadline/hop cell.",
            "not_established": "The calculation does not choose a deployment response delay, establish p_det/p_data, include contention or queueing, or demonstrate controller value.",
            "next_step": "Register a finite source-qualified or explicitly bracketed response-delay and error-coordinate set, then implement the SU service adapter and validate it against these endpoint thresholds before E1-B.",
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
