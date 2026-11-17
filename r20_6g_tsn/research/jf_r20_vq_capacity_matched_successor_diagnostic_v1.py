"""Necessary capacity region for the capacity-matched JF-R20-VQ successor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_capacity_matched_successor_diagnostic_v1.json"
)


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def radio_tb_upper(uplink_symbols: int, contract: Dict[str, Any]) -> int:
    radio = contract["radio_envelope"]
    if not radio["available_uplink_symbols"]["minimum"] <= uplink_symbols <= radio[
        "available_uplink_symbols"
    ]["maximum"]:
        raise ValueError("uplink symbol count outside registered 1 ms range")
    lanes_per_pair = radio["controlled_rbs"] // radio["data_tb_shape"]["rbs"]
    geometry = lanes_per_pair * (uplink_symbols // radio["data_tb_shape"]["symbols"])
    scalar = (
        radio["controlled_rbs"] * uplink_symbols
        - radio["minimum_positive_cb_prb_symbols"]
    ) // radio["data_tb_shape"]["prb_symbols"]
    return max(0, min(geometry, scalar))


def _minimum_uplink_symbols(required_tbs: int, total_periods: int, contract: Dict[str, Any]) -> int | None:
    maximum = contract["radio_envelope"]["available_uplink_symbols"]["maximum"]
    for uplink_symbols in range(maximum + 1):
        if total_periods * radio_tb_upper(uplink_symbols, contract) >= required_tbs:
            return uplink_symbols
    return None


def diagnostic_summary(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    traffic = contract["traffic_and_contract"]
    sensitivity_rate = traffic["absolute_timely_rate_sensitivity_only"]
    total_periods = traffic["arrival_periods"] + traffic["generous_drain_periods"]
    periodic_timely = math.ceil(sensitivity_rate * traffic["periodic_messages"])
    cqf_per_ms = contract["cqf_envelope"]["common_path_frames_per_ms"]
    cqf_total = total_periods * cqf_per_ms
    max_u = contract["radio_envelope"]["available_uplink_symbols"]["maximum"]

    cells = []
    for population in traffic["event_populations"]:
        event_timely = math.ceil(sensitivity_rate * population)
        for event_tb_demand in traffic["event_tb_demands"]:
            required_tbs = periodic_timely + event_timely * event_tb_demand
            required_frames = periodic_timely + event_timely
            minimum_u = _minimum_uplink_symbols(required_tbs, total_periods, contract)
            radio_feasible = minimum_u is not None
            cqf_feasible = required_frames <= cqf_total
            radio_event_ceiling = max(
                0,
                (
                    total_periods * radio_tb_upper(max_u, contract)
                    - periodic_timely
                )
                // event_tb_demand,
            )
            cqf_event_ceiling = max(0, cqf_total - periodic_timely)
            event_ceiling = min(population, radio_event_ceiling, cqf_event_ceiling)
            cells.append(
                {
                    "event_population": population,
                    "event_tb_demand": event_tb_demand,
                    "sensitivity_absolute_timely_rate": sensitivity_rate,
                    "sensitivity_required_timely_event_messages": event_timely,
                    "sensitivity_required_radio_tbs": required_tbs,
                    "sensitivity_required_common_path_frames": required_frames,
                    "sensitivity_minimum_uplink_symbols_per_ms_radio_only": minimum_u,
                    "sensitivity_radio_necessary_feasible_within_28_symbols": radio_feasible,
                    "sensitivity_common_path_cqf_necessary_feasible": cqf_feasible,
                    "sensitivity_joint_necessary_feasible": radio_feasible and cqf_feasible,
                    "max_event_timely_fraction_at_28_ul_symbols_and_current_cqf": event_ceiling
                    / population,
                }
            )

    light_one_tb = next(
        cell
        for cell in cells
        if cell["event_population"] == 10000 and cell["event_tb_demand"] == 1
    )
    heavy_one_tb = next(
        cell
        for cell in cells
        if cell["event_population"] == 50000 and cell["event_tb_demand"] == 1
    )
    controls = {
        "legacy_noma_not_silently_reintroduced": contract["adjudication"][
            "legacy_direct_data_ctu_noma_in_rel20_main_arm"
        ]
        == "not_admissible_under_registered_parameter_precedence",
        "no_unsourced_tdd_default_selected": contract["radio_envelope"][
            "available_uplink_symbols"
        ]["default"]
        is None,
        "current_four_symbol_slice_reproduces_seven_tb_cap": radio_tb_upper(4, contract)
        == 7,
        "full_symbol_range_is_bounded": radio_tb_upper(28, contract) == 55,
        "no_scientific_controller_execution": all(
            value == 0 for value in contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    assert light_one_tb["sensitivity_minimum_uplink_symbols_per_ms_radio_only"] == 7
    assert heavy_one_tb["sensitivity_minimum_uplink_symbols_per_ms_radio_only"] == 27
    assert light_one_tb["sensitivity_joint_necessary_feasible"]
    assert not heavy_one_tb["sensitivity_joint_necessary_feasible"]

    return {
        "status": "FULL_GRID_CAPACITY_ENVELOPE_CLOSED__TDD_POINT_AND_VQ_TARGET_UNCLOSED",
        "controls": controls,
        "radio_capacity_by_uplink_symbols": [
            {"uplink_symbols_per_ms": value, "tb_upper_per_ms": radio_tb_upper(value, contract)}
            for value in range(max_u + 1)
        ],
        "capacity_cells": cells,
        "key_findings": {
            "relative_class_protection_tolerance": traffic[
                "registered_relative_class_drop_tolerance"
            ],
            "absolute_vq_service_targets": traffic["absolute_vq_service_targets"],
            "light_one_tb_sensitivity_minimum_uplink_symbols_radio_only": light_one_tb[
                "sensitivity_minimum_uplink_symbols_per_ms_radio_only"
            ],
            "light_one_tb_sensitivity_joint_necessary_feasible": light_one_tb[
                "sensitivity_joint_necessary_feasible"
            ],
            "heavy_one_tb_sensitivity_minimum_uplink_symbols_radio_only": heavy_one_tb[
                "sensitivity_minimum_uplink_symbols_per_ms_radio_only"
            ],
            "heavy_one_tb_sensitivity_common_path_cqf_feasible": heavy_one_tb[
                "sensitivity_common_path_cqf_necessary_feasible"
            ],
            "heavy_one_tb_max_event_timely_fraction_current_common_path": heavy_one_tb[
                "max_event_timely_fraction_at_28_ul_symbols_and_current_cqf"
            ],
        },
        "interpretation": {
            "mainline": "The Rel-20 two-stage main arm is not disproved by the old four-symbol M0 slice. Under a sensitivity-only 99.9% absolute target, a light-load one-TB cell first clears aggregate radio and common-path CQF necessary bounds at seven UL symbols/ms. This is not a registered SLA, sufficiency, or performance result.",
            "heavy_branch": "Under the same sensitivity-only target, the 50,000-event branch is blocked by the current common CQF path even with 28 UL symbols/ms. It remains a valid overload-throughput stress cell; the old relative 0.001 no-harm rule does not require 99.9% absolute delivery.",
            "contract": "The registered 0.001 is a relative class-protection tolerance against optimized static. Absolute VQ targets rho remain unregistered, so contract feasibility is currently unknown rather than false.",
            "next_step": "Freeze the actual constrained objective before any business run: maximize full-arrival timely event throughput subject to source-qualified periodic protection, and specify any additional event service-share debt explicitly. Freeze a TDD UL-symbol scenario coordinate, estimated-debt update, configuration lead time, and the existing common-path CQF boundary.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        diagnostic_summary(load_contract(args.contract)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
