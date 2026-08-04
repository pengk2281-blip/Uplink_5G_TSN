"""Round 54b GF collision mode sweep.

Tests 3 gf_collision_mode variants with partial_sic(f=0.85) as GB baseline.
Hypothesis: light scenario overshoot (+5-7pp) stems from GF collision handling,
not GB SIC. If paper allows partial collision decoding, fewer flows enter GB,
reducing enhancement ratio.

Usage: python sweep_gf_collision.py
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.assumptions import PAPER_TARGETS
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.scoring import improvement_metrics


def run_one(distribution, scenario, gf_collision_mode, num_subframes=1000, eval_runs=3, seed=42):
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    # Keep partial_sic(f=0.85) as GB baseline
    sim.params.gb_sic_mode = "partial_sic"
    sim.params.gb_sic_cancellation_factor = 0.85
    sim.params.gf_collision_mode = gf_collision_mode

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    metrics = improvement_metrics(results, "default", 5)
    diag = results.get("diagnostics", {})
    gb_total = diag.get("gb_attempted", 0)
    gb_success = diag.get("gb_success", 0)
    gb_rate = (gb_success / gb_total * 100) if gb_total > 0 else 0.0
    gf_total = diag.get("gf_success", 0) + diag.get("gf_failed", 0)
    gf_success = diag.get("gf_success", 0)
    gf_rate = (gf_success / gf_total * 100) if gf_total > 0 else 0.0
    return metrics, gb_rate, gf_rate


def main():
    modes = ["all_fail", "decode_strongest", "full_sic"]
    print("=" * 105)
    print("Round 54b GF Collision Mode Sweep (1000sf x 3 runs, -132 dBm, partial_sic f=0.85)")
    print("Hypothesis: light overshoot stems from GF collision handling")
    print("=" * 105)

    print(f"\n{'Mode':<20} {'Scenario':<14} {'Target':>8} {'Value':>8} {'Err':>8} {'GB%':>7} {'GF%':>7}")
    print("-" * 80)

    results_summary = {}
    for mode in modes:
        results_summary[mode] = {}
        norm_l1_values = []
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            metrics, gb_rate, gf_rate = run_one(distribution, scenario, mode)
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            err = value - target
            abs_err_norm = abs(value - target) / abs(target) if target else abs(value)
            norm_l1_values.append(abs_err_norm)
            label = f"{distribution[:3]}/{scenario[:5]}"
            print(f"{mode:<20} {label:<14} {target:>8.2f} {value:>8.2f} {err:>+8.2f} {gb_rate:>6.1f}% {gf_rate:>6.1f}%")
            results_summary[mode][f"{distribution}_{scenario}"] = {
                "value": value, "target": target, "err": err,
                "gb_rate": gb_rate, "gf_rate": gf_rate, "metric": metric_name,
            }
        non_qual_errors = [v for k, v in zip(results_summary[mode].keys(), norm_l1_values)
                          if not PAPER_TARGETS[(k.split('_')[0], k.split('_')[1])].get("qualitative")]
        norm_l1_non_qual = sum(non_qual_errors) / len(non_qual_errors) if non_qual_errors else 0
        norm_l1_all = sum(norm_l1_values) / len(norm_l1_values)
        results_summary[mode]["norm_l1_all"] = norm_l1_all
        results_summary[mode]["norm_l1_non_qual"] = norm_l1_non_qual
        print(f"{mode:<20} {'NormL1(3q)':<14} {'':>8} {norm_l1_non_qual:>8.4f}")
        print()

    print("=" * 105)
    print("SUMMARY (sorted by NormL1 non-qualitative)")
    print("=" * 105)
    sorted_modes = sorted(results_summary.items(), key=lambda x: x[1]["norm_l1_non_qual"])
    print(f"\n{'Rank':<6} {'Mode':<20} {'NormL1(3q)':>12} {'NormL1(all)':>12}")
    print("-" * 55)
    for rank, (mode, data) in enumerate(sorted_modes, 1):
        marker = " ← BEST" if rank == 1 else ""
        print(f"{rank:<6} {mode:<20} {data['norm_l1_non_qual']:>12.4f} {data['norm_l1_all']:>12.4f}{marker}")

    print(f"\n{'Scenario':<14}", end="")
    for mode in modes:
        print(f" {mode:>16}", end="")
    print("  Target")
    print("-" * 80)
    for case_key in ["beta_light", "beta_heavy", "poisson_light", "poisson_heavy"]:
        dist, scen = case_key.split("_")
        target = float(PAPER_TARGETS[(dist, scen)]["target"])
        print(f"{case_key:<14}", end="")
        for mode in modes:
            v = results_summary[mode][case_key]["value"]
            print(f" {v:>16.2f}", end="")
        print(f"  {target:.2f}")


if __name__ == "__main__":
    main()
