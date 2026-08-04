"""Round 54 GB-SIC mode sweep.

Tests 4 gb_sic_mode variants to determine which best matches paper Fig.6/7
targets while maintaining Poisson match. Hypothesis: paper "especially with
Poisson" suggests paper's GB is less effective than our full_sic.

Usage: python sweep_gb_sic_mode.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.assumptions import PAPER_TARGETS, fig67_profile_metadata
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices


def run_one_case(distribution, scenario, gb_sic_mode, num_subframes=1000, eval_runs=3, seed=42):
    """Run one (dist, scenario, mode) case and return improvement metrics."""
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        "paper_public",
    )
    sim.params.gb_sic_mode = gb_sic_mode

    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs,
            success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )

    from reproduction.scoring import improvement_metrics
    metrics = improvement_metrics(results, "default", 5)

    # Compute GB success rate for diagnostics
    diag = results.get("diagnostics", {})
    gb_total = diag.get("gb_attempted", 0)
    gb_success = diag.get("gb_success", 0)
    gb_rate = (gb_success / gb_total * 100) if gb_total > 0 else 0.0

    return metrics, gb_rate


def main():
    # Round 54a: 4 discrete modes
    modes = ["full_sic", "no_sic", "collision_strict", "limited_sic"]
    # Round 54b: partial_sic sweep (factor in [0, 1])
    partial_factors = [0.3, 0.5, 0.7, 0.85]

    print("=" * 100)
    print("Round 54 GB-SIC Mode Sweep (1000sf x 3 runs, -132 dBm)")
    print("Hypothesis: paper's GB is less effective than full_sic")
    print("=" * 100)

    # Header
    print(f"\n{'Mode':<22} {'Scenario':<14} {'Target':>8} {'Value':>8} {'Err':>8} {'GB%':>7}")
    print("-" * 75)

    results_summary = {}

    # Run discrete modes
    for mode in modes:
        results_summary[mode] = {}
        norm_l1_values = []
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            metrics, gb_rate = run_one_case(distribution, scenario, mode)
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            err = value - target
            abs_err_norm = abs(value - target) / abs(target) if target else abs(value)
            norm_l1_values.append(abs_err_norm)
            label = f"{distribution[:3]}/{scenario[:5]}"
            print(f"{mode:<22} {label:<14} {target:>8.2f} {value:>8.2f} {err:>+8.2f} {gb_rate:>6.1f}%")
            results_summary[mode][f"{distribution}_{scenario}"] = {
                "value": value, "target": target, "err": err, "gb_rate": gb_rate,
                "metric": metric_name,
            }
        non_qual_errors = [v for k, v in zip(results_summary[mode].keys(), norm_l1_values)
                          if not PAPER_TARGETS[(k.split('_')[0], k.split('_')[1])].get("qualitative")]
        norm_l1_non_qual = sum(non_qual_errors) / len(non_qual_errors) if non_qual_errors else 0
        norm_l1_all = sum(norm_l1_values) / len(norm_l1_values)
        results_summary[mode]["norm_l1_all"] = norm_l1_all
        results_summary[mode]["norm_l1_non_qual"] = norm_l1_non_qual
        print(f"{mode:<22} {'NormL1(3q)':<14} {'':>8} {norm_l1_non_qual:>8.4f}")
        print()

    # Run partial_sic sweep
    for factor in partial_factors:
        mode = f"partial_sic(f={factor})"
        results_summary[mode] = {}
        norm_l1_values = []
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            np.random.seed(42)
            sim = make_sim_from_profile(
                scenario_devices(scenario), 1000, distribution, scenario,
                paper_t_sub(distribution, scenario), "paper_public",
            )
            sim.params.gb_sic_mode = "partial_sic"
            sim.params.gb_sic_cancellation_factor = factor
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                results = sim.run_5g_side_comparison(
                    num_runs=3, success_metric="deadline_satisfied",
                    paired_framework_randomness=False,
                )
            from reproduction.scoring import improvement_metrics
            metrics = improvement_metrics(results, "default", 5)
            diag = results.get("diagnostics", {})
            gb_total = diag.get("gb_attempted", 0)
            gb_success = diag.get("gb_success", 0)
            gb_rate = (gb_success / gb_total * 100) if gb_total > 0 else 0.0
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            err = value - target
            abs_err_norm = abs(value - target) / abs(target) if target else abs(value)
            norm_l1_values.append(abs_err_norm)
            label = f"{distribution[:3]}/{scenario[:5]}"
            print(f"{mode:<22} {label:<14} {target:>8.2f} {value:>8.2f} {err:>+8.2f} {gb_rate:>6.1f}%")
            results_summary[mode][f"{distribution}_{scenario}"] = {
                "value": value, "target": target, "err": err, "gb_rate": gb_rate,
                "metric": metric_name,
            }
        non_qual_errors = [v for k, v in zip(results_summary[mode].keys(), norm_l1_values)
                          if not PAPER_TARGETS[(k.split('_')[0], k.split('_')[1])].get("qualitative")]
        norm_l1_non_qual = sum(non_qual_errors) / len(non_qual_errors) if non_qual_errors else 0
        norm_l1_all = sum(norm_l1_values) / len(norm_l1_values)
        results_summary[mode]["norm_l1_all"] = norm_l1_all
        results_summary[mode]["norm_l1_non_qual"] = norm_l1_non_qual
        print(f"{mode:<22} {'NormL1(3q)':<14} {'':>8} {norm_l1_non_qual:>8.4f}")
        print()

    # Summary comparison
    print("=" * 100)
    print("SUMMARY (sorted by NormL1 non-qualitative, lower is better)")
    print("=" * 100)
    sorted_modes = sorted(results_summary.items(), key=lambda x: x[1]["norm_l1_non_qual"])
    print(f"\n{'Rank':<6} {'Mode':<22} {'NormL1(3q)':>12} {'NormL1(all)':>12}")
    print("-" * 55)
    for rank, (mode, data) in enumerate(sorted_modes, 1):
        marker = " ← BEST" if rank == 1 else ""
        print(f"{rank:<6} {mode:<22} {data['norm_l1_non_qual']:>12.4f} {data['norm_l1_all']:>12.4f}{marker}")

    # Per-scenario comparison
    all_modes = modes + [f"partial_sic(f={f})" for f in partial_factors]
    print(f"\n{'Scenario':<14}", end="")
    for mode in all_modes:
        print(f" {mode[:14]:>14}", end="")
    print("  Target")
    print("-" * 100)
    for case_key in ["beta_light", "beta_heavy", "poisson_light", "poisson_heavy"]:
        dist, scen = case_key.split("_")
        target = float(PAPER_TARGETS[(dist, scen)]["target"])
        print(f"{case_key:<14}", end="")
        for mode in all_modes:
            v = results_summary[mode][case_key]["value"]
            print(f" {v:>14.2f}", end="")
        print(f"  {target:.2f}")


if __name__ == "__main__":
    main()
