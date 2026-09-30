"""Diagnose Beta peak-window assumptions for paper Fig. 6/7.

The paper says Beta traffic is compared "at the flow peak" but does not publish
the exact peak extraction rule. This script keeps that uncertainty explicit by
reusing one simulation result and scoring several plausible window definitions.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from reproduction.grids import FlowMix, parse_flow_mix_grid, parse_window_half_widths
from reproduction.scoring import (
    normalized_abs_error,
    peak_window_indices,
    window_improvement as improvement_for_window,
)
from reproduction.core.simulation_v4 import FullSimulationV4


BETA_TARGETS = {
    "heavy": 100.0,
    "light": 13.71,
}


def _window_stats(results: Dict, lo: int, hi: int, target: float, mode: str) -> Dict:
    value = improvement_for_window(results, lo, hi)
    flow_counts = np.asarray(results["flow_counts_avg"], dtype=float)
    return {
        "mode": mode,
        "window": [lo, hi],
        "center": int((lo + hi - 1) // 2),
        "width": int(hi - lo),
        "value": value,
        "target": target,
        "abs_error": abs(value - target),
        "normalized_abs_error": normalized_abs_error(value, target),
        "mean_flow_count": float(flow_counts[lo:hi].mean()),
    }


def theoretical_beta_peak(num_subframes: int) -> int:
    """Beta(3,4) mode from the paper's traffic equation: (3-1)/(3+4-2)=0.4."""
    return int(0.4 * num_subframes)


def max_flow_window(results: Dict, half_width: int) -> Tuple[int, int]:
    """Choose the candidate window with the largest average arrival count."""
    flow_counts = np.asarray(results["flow_counts_avg"], dtype=float)
    best = None
    for center in range(len(flow_counts)):
        lo, hi = peak_window_indices(len(flow_counts), center, half_width)
        score = float(flow_counts[lo:hi].mean())
        if best is None or score > best[0]:
            best = (score, lo, hi)
    assert best is not None
    return best[1], best[2]


def oracle_improvement_window(results: Dict, half_width: int) -> Tuple[int, int]:
    """Diagnostic upper-bound window: pick the window with maximum improvement."""
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    best = None
    for center in range(len(gb)):
        lo, hi = peak_window_indices(len(gb), center, half_width)
        score = improvement_for_window(results, lo, hi)
        if best is None or score > best[0]:
            best = (score, lo, hi)
    assert best is not None
    return best[1], best[2]


def _run_beta_case(
    scenario: str,
    num_subframes: int,
    eval_runs: int,
    eta: float,
    gb_polling_ctus: int,
    flow_mix: FlowMix,
    seed: int,
    quiet: bool,
) -> Dict:
    np.random.seed(seed)
    num_devices = 10000 if scenario == "light" else 50000
    sim = FullSimulationV4(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution="beta",
        scenario=scenario,
        t_sub=1000,
        path_loss_model="paper_eta",
        path_loss_exponent=eta,
    )
    sim.params.gb_polling_ctus_per_reserved_slot = gb_polling_ctus
    sim.params.flow_type_probabilities = flow_mix

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            return sim.run_5g_side_comparison(num_runs=eval_runs)
    return sim.run_5g_side_comparison(num_runs=eval_runs)


def analyze_peak_windows(
    results: Dict,
    target: float,
    half_widths: Iterable[int],
) -> Dict:
    rows = []
    num_subframes = len(results["gb_enhanced_avg"])
    theoretical_center = theoretical_beta_peak(num_subframes)
    actual_single_center = int(np.argmax(np.asarray(results["flow_counts_avg"], dtype=float)))

    for half_width in half_widths:
        lo, hi = peak_window_indices(num_subframes, theoretical_center, half_width)
        rows.append(_window_stats(results, lo, hi, target, f"theoretical_center_hw{half_width}"))

        lo, hi = peak_window_indices(num_subframes, actual_single_center, half_width)
        rows.append(_window_stats(results, lo, hi, target, f"actual_single_peak_hw{half_width}"))

        lo, hi = max_flow_window(results, half_width)
        rows.append(_window_stats(results, lo, hi, target, f"max_arrival_window_hw{half_width}"))

        lo, hi = oracle_improvement_window(results, half_width)
        row = _window_stats(results, lo, hi, target, f"oracle_max_improvement_hw{half_width}")
        row["diagnostic_only"] = True
        rows.append(row)

    rows.sort(key=lambda row: (row["normalized_abs_error"], row["abs_error"]))
    return {
        "theoretical_beta_peak_subframe": theoretical_center,
        "actual_single_peak_subframe": actual_single_center,
        "rows": rows,
        "best": rows[0] if rows else None,
        "best_non_oracle": next(
            (row for row in rows if not row.get("diagnostic_only")),
            None,
        ),
    }


def scan_beta_peak_windows(
    half_widths: Iterable[int],
    scenarios: Iterable[str],
    num_subframes: int,
    eval_runs: int,
    eta: float,
    gb_polling_ctus: int,
    flow_mix: FlowMix,
    seed: int,
    quiet: bool = True,
) -> Dict:
    cases = {}
    for case_index, scenario in enumerate(scenarios):
        results = _run_beta_case(
            scenario,
            num_subframes,
            eval_runs,
            eta,
            gb_polling_ctus,
            flow_mix,
            seed + case_index,
            quiet,
        )
        cases[scenario] = analyze_peak_windows(
            results,
            BETA_TARGETS[scenario],
            half_widths,
        )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "num_subframes": num_subframes,
        "eval_runs": eval_runs,
        "seed": seed,
        "eta": eta,
        "gb_polling_ctus_per_reserved_slot": gb_polling_ctus,
        "flow_type_probabilities": {
            "emergency_stop": flow_mix[0],
            "closed_loop": flow_mix[1],
            "level_alarm": flow_mix[2],
        },
        "assumption_status": {
            "peak_window": "paper says at the flow peak but does not publish the extraction rule",
            "oracle_max_improvement": "diagnostic upper bound only; not a paper-faithful default",
        },
        "targets": BETA_TARGETS,
        "cases": cases,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan Beta peak-window assumptions.")
    parser.add_argument("--window-half-widths", default="0-10:1")
    parser.add_argument("--scenarios", default="heavy,light")
    parser.add_argument("--num-subframes", type=int, default=120)
    parser.add_argument("--eval-runs", type=int, default=1)
    parser.add_argument("--eta", type=float, default=4.0)
    parser.add_argument("--gb-polling-ctus", type=int, default=1)
    parser.add_argument("--flow-mix", default="0.3/0.6/0.1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/legacy_5g/results/beta_peak_window_scan.json"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenarios = [item.strip() for item in args.scenarios.split(",") if item.strip()]
    unknown = sorted(set(scenarios) - set(BETA_TARGETS))
    if unknown:
        raise ValueError(f"unknown scenarios: {unknown}")
    flow_mixes = parse_flow_mix_grid(args.flow_mix)
    if len(flow_mixes) != 1:
        raise ValueError("--flow-mix accepts exactly one ES/CL/LA triple")

    result = scan_beta_peak_windows(
        parse_window_half_widths(args.window_half_widths),
        scenarios,
        args.num_subframes,
        args.eval_runs,
        args.eta,
        args.gb_polling_ctus,
        flow_mixes[0],
        args.seed,
        quiet=not args.verbose,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    for scenario, case in result["cases"].items():
        best_non_oracle = case["best_non_oracle"]
        best = case["best"]
        print(
            f"{scenario}: best_non_oracle={best_non_oracle['value']:.2f}% "
            f"mode={best_non_oracle['mode']} target={best_non_oracle['target']:.2f}%"
        )
        print(
            f"{scenario}: best_any={best['value']:.2f}% "
            f"mode={best['mode']} target={best['target']:.2f}%"
        )
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
