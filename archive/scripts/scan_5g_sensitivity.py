"""Scan Fig. 6/7 5G-side sensitivity assumptions.

The paper publishes the frame structure, Beta/Poisson traffic equations, and
the GB polling idea, but it does not publish every effective simulator knob.
This scanner keeps those knobs explicit and writes evidence to JSON instead of
silently changing production defaults.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from scan_path_loss_eta import (
    PAPER_TARGETS,
    parse_float_grid,
)
from reproduction.grids import FlowMix, parse_flow_mix_grid, parse_int_grid
from reproduction.scoring import (
    PEAK_WINDOW_MODES,
    improvement_metrics as _improvement_metrics,
    normalized_abs_error,
    score_cases,
    select_peak_window,
)
from reproduction.results import build_result_metadata
from reproduction.core.simulation_v4 import FullSimulationV4


def case_seed(base_seed: int, case_index: int) -> int:
    """Stable per-target seed so parameter rows compare the same traffic draw."""
    return int(base_seed) + int(case_index)


def _run_case(
    eta: float,
    gb_polling_ctus: float,
    flow_mix: FlowMix,
    distribution: str,
    scenario: str,
    num_subframes: int,
    eval_runs: int,
    quiet: bool,
    seed: int,
    peak_window_mode: str,
    peak_window_half_width: int,
    ctu_allocation_mode: str = "mcg_only",
) -> Dict[str, float]:
    np.random.seed(seed)
    num_devices = 10000 if scenario == "light" else 50000
    sim = FullSimulationV4(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=1000,
        path_loss_model="paper_eta",
        path_loss_exponent=eta,
    )
    sim.params.gb_polling_ctus_per_reserved_slot = gb_polling_ctus
    sim.params.flow_type_probabilities = flow_mix
    sim.params.ctu_allocation_mode = ctu_allocation_mode

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(num_runs=eval_runs)
    else:
        results = sim.run_5g_side_comparison(num_runs=eval_runs)
    return _improvement_metrics(results, peak_window_mode, peak_window_half_width)


def scan_sensitivity(
    etas: Iterable[float],
    gb_polling_ctus_values: Iterable[float],
    flow_mixes: Iterable[FlowMix],
    num_subframes: int,
    eval_runs: int,
    quiet: bool = True,
    base_seed: int = 42,
    peak_window_mode: str = "default",
    peak_window_half_width: int = 2,
    ctu_allocation_mode: str = "mcg_only",
) -> Dict:
    rows = []
    for eta, gb_polling_ctus, flow_mix in itertools.product(
        etas, gb_polling_ctus_values, flow_mixes
    ):
        cases = {}
        for case_index, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
            metrics = _run_case(
                eta,
                gb_polling_ctus,
                flow_mix,
                distribution,
                scenario,
                num_subframes,
                eval_runs,
                quiet,
                case_seed(base_seed, case_index),
                peak_window_mode,
                peak_window_half_width,
                ctu_allocation_mode,
            )
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            cases[f"{distribution}_{scenario}"] = {
                "metric": metric_name,
                "value": value,
                "target": target,
                "abs_error": abs(value - target),
                "normalized_abs_error": normalized_abs_error(value, target),
                "peak_window": [
                    int(metrics.get("peak_window_lo", -1)),
                    int(metrics.get("peak_window_hi", -1)),
                ] if metric_name == "peak" else None,
            }

        scores = score_cases(cases)
        rows.append(
            {
                "eta": eta,
                "gb_polling_ctus_per_reserved_slot": gb_polling_ctus,
                "flow_type_probabilities": {
                    "emergency_stop": flow_mix[0],
                    "closed_loop": flow_mix[1],
                    "level_alarm": flow_mix[2],
                },
                **scores,
                "cases": cases,
            }
        )

    rows.sort(key=lambda row: (row["normalized_l1"], row["absolute_l1"]))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "num_subframes": num_subframes,
        "eval_runs": eval_runs,
        "base_seed": base_seed,
        "peak_window_mode": peak_window_mode,
        "peak_window_half_width": peak_window_half_width,
        "targets": {f"{d}_{s}": spec for (d, s), spec in PAPER_TARGETS.items()},
        "assumption_status": {
            "eta": "not published by paper",
            "gb_polling_ctus_per_reserved_slot": "effective control-overhead assumption",
            "flow_type_probabilities": "paper states CL is main aperiodic flow but gives no proportions",
        },
        "metadata": build_result_metadata(
            profile="paper_public",
            num_subframes=num_subframes,
            eval_runs=eval_runs,
            seed=base_seed,
            peak_window_mode=peak_window_mode,
            peak_window_half_width=peak_window_half_width,
        ),
        "rows": rows,
        "best": rows[0] if rows else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan Fig. 6/7 5G sensitivity assumptions.")
    parser.add_argument("--etas", default="4.0")
    parser.add_argument("--gb-polling-ctus", default="1.0-3.0:0.5")
    parser.add_argument(
        "--flow-mixes",
        default="0.3/0.6/0.1",
        help="Semicolon-separated ES/CL/LA probabilities, e.g. '0.3/0.6/0.1;0.1/0.8/0.1'.",
    )
    parser.add_argument("--num-subframes", type=int, default=120)
    parser.add_argument("--eval-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--peak-window-mode", choices=PEAK_WINDOW_MODES, default="default")
    parser.add_argument("--peak-window-half-width", type=int, default=2)
    parser.add_argument("--ctu-allocation-mode", choices=["mcg_only", "shared"], default="mcg_only",
                        help="CTU allocation: mcg_only (64 CTU for MCG, GB separate) or shared (64 CTU across MCG+reserved)")
    parser.add_argument("--output", type=Path, default=Path("artifacts/legacy_5g/results/5g_sensitivity_scan.json"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = scan_sensitivity(
        parse_float_grid(args.etas),
        parse_float_grid(args.gb_polling_ctus),
        parse_flow_mix_grid(args.flow_mixes),
        args.num_subframes,
        args.eval_runs,
        quiet=not args.verbose,
        base_seed=args.seed,
        peak_window_mode=args.peak_window_mode,
        peak_window_half_width=args.peak_window_half_width,
        ctu_allocation_mode=args.ctu_allocation_mode,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    best = result["best"]
    if best:
        print(
            "Best "
            f"eta={best['eta']} "
            f"gb_polling_ctus={best['gb_polling_ctus_per_reserved_slot']} "
            f"flow_mix={best['flow_type_probabilities']} "
            f"normalized_l1={best['normalized_l1']:.4f} "
            f"absolute_l1={best['absolute_l1']:.2f}"
        )
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
