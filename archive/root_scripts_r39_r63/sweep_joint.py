"""Round 54c Joint GF-collision × GB-SIC sweep.

Find best combination. Key insight from R54b:
- full_sic GF collision: light perfect (BeL=13.99, PoL=7.57) but heavy collapses
- all_fail GF collision: light overshoots but heavy OK
Hypothesis: combining moderate GF collision decoding with strong GB SIC may
satisfy both light (less GB candidates) and heavy (strong GB rescue).

Usage: python sweep_joint.py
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


def run_one(distribution, scenario, gf_mode, gb_mode, gb_factor=1.0,
            num_subframes=1000, eval_runs=3, seed=42):
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    sim.params.gf_collision_mode = gf_mode
    sim.params.gb_sic_mode = gb_mode
    if gb_mode == "partial_sic":
        sim.params.gb_sic_cancellation_factor = gb_factor

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    metrics = improvement_metrics(results, "default", 5)
    return metrics


def main():
    # Test promising combinations
    configs = [
        # (gf_mode, gb_mode, gb_factor, label)
        ("all_fail",        "full_sic",    1.0,  "all_fail + full_sic"),
        ("all_fail",        "partial_sic", 0.85, "all_fail + partial(0.85)"),  # R54 baseline
        ("decode_strongest","full_sic",    1.0,  "decode_strong + full_sic"),
        ("decode_strongest","partial_sic", 0.85, "decode_strong + partial(0.85)"),
        ("decode_strongest","no_sic",      0.0,  "decode_strong + no_sic"),
        ("full_sic",        "full_sic",    1.0,  "full_sic + full_sic"),
        ("full_sic",        "partial_sic", 0.85, "full_sic + partial(0.85)"),  # R54b
    ]

    print("=" * 110)
    print("Round 54c Joint GF-collision x GB-SIC Sweep (1000sf x 3 runs, -132 dBm)")
    print("=" * 110)

    print(f"\n{'Config':<35} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'NormL1(3q)':>11} {'NormL1(all)':>12}")
    print("-" * 100)

    results_list = []
    for gf_mode, gb_mode, gb_factor, label in configs:
        norm_l1_values = []
        values = {}
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            metrics = run_one(distribution, scenario, gf_mode, gb_mode, gb_factor)
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            abs_err_norm = abs(value - target) / abs(target) if target else abs(value)
            norm_l1_values.append(abs_err_norm)
            values[f"{distribution}_{scenario}"] = value

        non_qual_errors = [v for k, v in zip(values.keys(), norm_l1_values)
                          if not PAPER_TARGETS[(k.split('_')[0], k.split('_')[1])].get("qualitative")]
        norm_l1_non_qual = sum(non_qual_errors) / len(non_qual_errors)
        norm_l1_all = sum(norm_l1_values) / len(norm_l1_values)

        bel = values["beta_light"]
        beh = values["beta_heavy"]
        pol = values["poisson_light"]
        poh = values["poisson_heavy"]
        print(f"{label:<35} {bel:>7.2f} {beh:>7.2f} {pol:>7.2f} {poh:>7.2f} {norm_l1_non_qual:>11.4f} {norm_l1_all:>12.4f}")

        results_list.append({
            "label": label, "bel": bel, "beh": beh, "pol": pol, "poh": poh,
            "norm_l1_3q": norm_l1_non_qual, "norm_l1_all": norm_l1_all,
        })

    print()
    print("Targets:                              13.71  ~100    8.68  40.13")
    print()

    # Summary
    print("=" * 110)
    print("SUMMARY (sorted by NormL1 non-qualitative)")
    print("=" * 110)
    sorted_results = sorted(results_list, key=lambda x: x["norm_l1_3q"])
    for rank, r in enumerate(sorted_results, 1):
        marker = " ← BEST" if rank == 1 else ""
        print(f"  {rank}. {r['label']:<35} NormL1(3q)={r['norm_l1_3q']:.4f}  BeL={r['bel']:.1f}  BeH={r['beh']:.1f}  PoL={r['pol']:.1f}  PoH={r['poh']:.1f}{marker}")


if __name__ == "__main__":
    main()
