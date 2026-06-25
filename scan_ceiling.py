"""Unified ceiling exploration scanner.

Scans polling x flow_mix x device_count space to find the parameter
combination that achieves 3/4 Fig.6/7 scenarios within 5pp tolerance.

Usage:
    python scan_ceiling.py --polling 1.0-3.0:0.25 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1" \
        --device-counts 10000,20000,50000 --num-subframes 100 --eval-runs 2
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from reproduction.assumptions import PAPER_TARGETS
from reproduction.grids import FlowMix, parse_flow_mix_grid, parse_float_grid
from reproduction.scoring import improvement_metrics, normalized_abs_error
from simulation_v4 import FullSimulationV4

TOL_PP = 5.0  # tolerance in percentage points


def parse_device_grid(spec: str) -> List[int]:
    """Parse device count grid: '10000,20000,50000' or '5000-20000:5000'."""
    if "-" in spec and ":" in spec:
        parts = spec.split("-")
        start = int(parts[0])
        rest = parts[1].split(":")
        end, step = int(rest[0]), int(rest[1])
        return list(range(start, end + 1, step))
    return [int(x) for x in spec.split(",")]


def run_ceiling_case(
    polling: float,
    flow_mix: FlowMix,
    device_count: int,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    quiet: bool = True,
    peak_window_half_width: int = 2,
) -> Dict[str, Any]:
    """Run all 4 Fig.6/7 scenarios with given parameters and return metrics."""
    results = {}
    for case_idx, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        np.random.seed(seed + case_idx)
        sim = FullSimulationV4(
            num_devices=device_count,
            num_subframes=num_subframes,
            distribution=distribution,
            scenario=scenario,
            t_sub=1000,
            path_loss_model="paper_eta",
            path_loss_exponent=4.0,
        )
        sim.params.gb_polling_ctus_per_reserved_slot = polling
        sim.params.flow_type_probabilities = flow_mix
        sim.params.ctu_allocation_mode = "shared"

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                raw = sim.run_5g_side_comparison(num_runs=eval_runs)
        else:
            raw = sim.run_5g_side_comparison(num_runs=eval_runs)

        metric_type = spec["metric"]
        peak_mode = "paper_peak" if metric_type == "peak" else "default"
        metrics = improvement_metrics(raw, peak_mode, peak_window_half_width)

        key = f"{distribution}_{scenario}"
        target = spec["target"]
        value = metrics[metric_type]
        dev = abs(value - target)
        results[key] = {
            "distribution": distribution,
            "scenario": scenario,
            "metric_type": metric_type,
            "value": value,
            "target": target,
            "abs_error": dev,
            "norm_error": normalized_abs_error(value, target),
            "hit": dev <= TOL_PP,
        }

    # Aggregate
    hit_count = sum(1 for r in results.values() if r["hit"])
    norm_l1 = sum(r["norm_error"] for r in results.values())
    abs_l1 = sum(r["abs_error"] for r in results.values())
    results["hit_count"] = hit_count
    results["norm_l1"] = norm_l1
    results["abs_l1"] = abs_l1
    return results


def scan_ceiling(
    polling_values: List[float],
    flow_mixes: List[FlowMix],
    device_counts: List[int],
    num_subframes: int,
    eval_runs: int,
    seed: int,
    quiet: bool = True,
) -> List[Dict[str, Any]]:
    """Run the full ceiling scan grid."""
    rows = []
    total = len(polling_values) * len(flow_mixes) * len(device_counts)
    idx = 0
    for polling in polling_values:
        for flow_mix in flow_mixes:
            for device_count in device_counts:
                idx += 1
                print(f"  [{idx}/{total}] poll={polling:.2f} mix={flow_mix} devs={device_count}",
                      flush=True)
                result = run_ceiling_case(
                    polling, flow_mix, device_count,
                    num_subframes, eval_runs, seed, quiet,
                )
                row = {
                    "polling": polling,
                    "flow_mix_es": flow_mix[0],
                    "flow_mix_cl": flow_mix[1],
                    "flow_mix_la": flow_mix[2],
                    "device_count": device_count,
                    "be_light_value": result["beta_light"]["value"],
                    "be_light_target": result["beta_light"]["target"],
                    "be_light_hit": result["beta_light"]["hit"],
                    "be_heavy_value": result["beta_heavy"]["value"],
                    "be_heavy_target": result["beta_heavy"]["target"],
                    "be_heavy_hit": result["beta_heavy"]["hit"],
                    "po_light_value": result["poisson_light"]["value"],
                    "po_light_target": result["poisson_light"]["target"],
                    "po_light_hit": result["poisson_light"]["hit"],
                    "po_heavy_value": result["poisson_heavy"]["value"],
                    "po_heavy_target": result["poisson_heavy"]["target"],
                    "po_heavy_hit": result["poisson_heavy"]["hit"],
                    "hit_count": result["hit_count"],
                    "norm_l1": result["norm_l1"],
                    "abs_l1": result["abs_l1"],
                }
                rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ceiling exploration scanner.")
    parser.add_argument("--polling", default="1.0-3.0:0.25",
                        help="Polling values: '1.0-3.0:0.25' or '1.0,1.5,2.0'")
    parser.add_argument("--flow-mixes", default="0.2/0.7/0.1;0.3/0.6/0.1;0.4/0.5/0.1;0.2/0.6/0.2",
                        help="Flow mix probabilities, semicolon-separated.")
    parser.add_argument("--device-counts", default="5000,10000,20000,50000",
                        help="Device count grid.")
    parser.add_argument("--num-subframes", type=int, default=100)
    parser.add_argument("--eval-runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/ceiling_coarse_scan.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    polling_values = parse_float_grid(args.polling)
    flow_mixes = parse_flow_mix_grid(args.flow_mixes)
    device_counts = parse_device_grid(args.device_counts)

    total = len(polling_values) * len(flow_mixes) * len(device_counts)
    print(f"Ceiling scan: {len(polling_values)} polling x {len(flow_mixes)} flow_mix "
          f"x {len(device_counts)} device_count = {total} combinations")
    print(f"Config: {args.num_subframes}sf, {args.eval_runs} runs, seed={args.seed}")
    print()

    rows = scan_ceiling(
        polling_values, flow_mixes, device_counts,
        args.num_subframes, args.eval_runs, args.seed,
    )

    # Save CSV
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {args.output}")

    # Print top 5 by norm_l1
    rows_sorted = sorted(rows, key=lambda r: r["norm_l1"])
    print(f"\nTop 5 by normalized L1:")
    print(f"  {'poll':>6} {'mix':>20} {'devs':>6} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'hit':>4} {'nL1':>6}")
    for r in rows_sorted[:5]:
        print(f"  {r['polling']:>6.2f} ({r['flow_mix_es']:.1f},{r['flow_mix_cl']:.1f},{r['flow_mix_la']:.1f})"
              f" {r['device_count']:>6}"
              f" {r['be_light_value']:>6.1f}% {r['be_heavy_value']:>6.1f}%"
              f" {r['po_light_value']:>6.1f}% {r['po_heavy_value']:>6.1f}%"
              f" {r['hit_count']:>4} {r['norm_l1']:>6.3f}")

    # Print 3/4 hits
    hits_34 = [r for r in rows if r["hit_count"] >= 3]
    if hits_34:
        print(f"\n*** {len(hits_34)} combinations achieved 3/4 or 4/4 hit! ***")
        for r in hits_34:
            print(f"  poll={r['polling']:.2f} mix=({r['flow_mix_es']},{r['flow_mix_cl']},{r['flow_mix_la']})"
                  f" devs={r['device_count']} hit={r['hit_count']}/4 nL1={r['norm_l1']:.3f}")
    else:
        print(f"\nNo combination achieved 3/4 hit. Best: {rows_sorted[0]['hit_count']}/4")


if __name__ == "__main__":
    main()
