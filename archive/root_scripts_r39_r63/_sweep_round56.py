"""Round 56: Targeted sweep to close the PoH gap.

Round 55b found decode_strongest m=6 + full_sic gives:
  BeL=12.57 (target 13.71, err -1.14), PoL=10.61 (target 8.68, err +1.93),
  PoH=22.70 (target 40.13, err -17.43)  <- PoH severely undershoots

R54 baseline (all_fail + partial_sic 0.85) gives:
  BeL=22.42 (overshoot +8.71), PoL=16.42 (overshoot +7.74),
  PoH=48.80 (overshoot +8.67)

Strategy: explore the gap between these two extremes:
1. Higher SINR margins (8, 10, 12, 15) with full_sic  -> more GB candidates -> higher PoH
2. Higher margins with partial_sic(0.85)              -> partial_sic lowers improvement
3. all_fail with lower partial_sic factors (0.70-0.85) -> uniform reduction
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
from system_model_v3 import create_system
from mcg_gf_noma_v3 import create_mcg_frameworks
from simulation_v4 import FlowGenerator, _clone_flows


def run_fig67_one(distribution, scenario, gf_mode, margin_db=0.0,
                  gb_sic_mode="full_sic", gb_factor=1.0,
                  num_subframes=1000, eval_runs=3, seed=42):
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    sim.params.gf_collision_mode = gf_mode
    sim.params.gf_collision_sinr_margin_db = margin_db
    sim.params.gb_sic_mode = gb_sic_mode
    if gb_sic_mode == "partial_sic":
        sim.params.gb_sic_cancellation_factor = gb_factor

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    metrics = improvement_metrics(results, "default", 5)
    return metrics


def run_fig8_one(distribution, scenario, gf_mode, margin_db=0.0,
                 gb_sic_mode="full_sic", gb_factor=1.0,
                 num_subframes=500, num_runs=2, seed=42):
    np.random.seed(seed)
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.gf_collision_mode = gf_mode
    params.gf_collision_sinr_margin_db = margin_db
    params.gb_sic_mode = gb_sic_mode
    if gb_sic_mode == "partial_sic":
        params.gb_sic_cancellation_factor = gb_factor

    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)

    proposed_total = 0
    mcg_total = 0

    for run in range(num_runs):
        np.random.seed(seed + run)
        fg = FlowGenerator(params, channel_model, num_devices, distribution,
                          paper_t_sub(distribution, scenario))

        proposed_success = 0
        mcg_success = 0

        for sf in range(num_subframes):
            flows_data = fg.generate_flows(sf, num_subframes)
            if not flows_data:
                continue
            devices, flows = zip(*flows_data)
            devices = list(devices)
            flows = list(flows)

            rng_state = np.random.get_state()

            np.random.set_state(rng_state)
            flows_mcg = _clone_flows(flows)
            results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
            mcg_success += sum(1 for r in results_mcg if r.success)

            np.random.set_state(rng_state)
            flows_gb = _clone_flows(flows)
            results_gb, _ = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf)
            proposed_success += sum(1 for r in results_gb if r.success)

        proposed_total += proposed_success
        mcg_total += mcg_success

    improvement = (proposed_total - mcg_total) / mcg_total * 100 if mcg_total else 0
    return improvement


def evaluate_config(gf_mode, margin_db, gb_sic_mode, gb_factor, label,
                    run_fig8=False):
    """Evaluate one config across all 4 Fig.6/7 scenarios + optional Fig.8."""
    norm_l1_values = []
    values = {}
    for (distribution, scenario), spec in PAPER_TARGETS.items():
        metrics = run_fig67_one(distribution, scenario, gf_mode, margin_db,
                                gb_sic_mode, gb_factor)
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        abs_err_norm = abs(value - target) / abs(target) if target else abs(value)
        norm_l1_values.append(abs_err_norm)
        values[f"{distribution}_{scenario}"] = value

    non_qual_errors = [v for k, v in zip(values.keys(), norm_l1_values)
                      if not PAPER_TARGETS[(k.split('_')[0], k.split('_')[1])].get("qualitative")]
    norm_l1_non_qual = sum(non_qual_errors) / len(non_qual_errors)

    bel = values["beta_light"]
    beh = values["beta_heavy"]
    pol = values["poisson_light"]
    poh = values["poisson_heavy"]

    result = {
        "label": label, "bel": bel, "beh": beh, "pol": pol, "poh": poh,
        "norm_l1_3q": norm_l1_non_qual,
    }

    if run_fig8:
        result["fig8_beh"] = run_fig8_one("beta", "heavy", gf_mode, margin_db,
                                          gb_sic_mode, gb_factor)
        result["fig8_poh"] = run_fig8_one("poisson", "heavy", gf_mode, margin_db,
                                          gb_sic_mode, gb_factor)
    else:
        result["fig8_beh"] = None
        result["fig8_poh"] = None

    return result


def print_result(r, show_fig8=True):
    fig8_str = ""
    if show_fig8 and r["fig8_beh"] is not None:
        fig8_str = f" {r['fig8_beh']:>7.1f}% {r['fig8_poh']:>7.1f}%"
    print(f"{r['label']:<48} {r['bel']:>7.2f} {r['beh']:>7.2f} {r['pol']:>7.2f} {r['poh']:>7.2f} "
          f"{r['norm_l1_3q']:>11.4f}{fig8_str}")


def main():
    # Phase 1: Broad sweep without Fig.8 (fast)
    configs_phase1 = [
        # (gf_mode, margin, gb_sic_mode, gb_factor, label, run_fig8)
        # Higher margins with full_sic (close PoH gap)
        ("decode_strongest", 8,  "full_sic",    1.0,  "ds m=8 + full_sic",        False),
        ("decode_strongest", 10, "full_sic",    1.0,  "ds m=10 + full_sic",       False),
        ("decode_strongest", 12, "full_sic",    1.0,  "ds m=12 + full_sic",       False),
        ("decode_strongest", 15, "full_sic",    1.0,  "ds m=15 + full_sic",       False),
        # Higher margins with partial_sic(0.85)
        ("decode_strongest", 8,  "partial_sic", 0.85, "ds m=8 + partial(0.85)",   False),
        ("decode_strongest", 10, "partial_sic", 0.85, "ds m=10 + partial(0.85)",  False),
        ("decode_strongest", 12, "partial_sic", 0.85, "ds m=12 + partial(0.85)",  False),
        ("decode_strongest", 15, "partial_sic", 0.85, "ds m=15 + partial(0.85)",  False),
        # all_fail with lower partial_sic factors (uniform reduction)
        ("all_fail",         0,  "partial_sic", 0.70, "all_fail + partial(0.70)", False),
        ("all_fail",         0,  "partial_sic", 0.75, "all_fail + partial(0.75)", False),
        ("all_fail",         0,  "partial_sic", 0.80, "all_fail + partial(0.80)", False),
        # Baselines for reference
        ("decode_strongest", 6,  "full_sic",    1.0,  "ds m=6 + full_sic [R55b]", False),
        ("all_fail",         0,  "partial_sic", 0.85, "all_fail + partial(0.85) [R54]", False),
    ]

    print("=" * 140)
    print("Round 56: Targeted PoH Gap Sweep (static track, -132 dBm, 1000sf x 3 runs)")
    print("Paper targets: BeL=13.71, BeH=~100, PoL=8.68, PoH=40.13, Fig.8 heavy~24%")
    print("=" * 140)

    print(f"\n{'Config':<48} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'NormL1(3q)':>11}")
    print("-" * 100)

    all_results = []
    for gf_mode, margin, gb_mode, gb_factor, label, run_fig8 in configs_phase1:
        r = evaluate_config(gf_mode, margin, gb_mode, gb_factor, label, run_fig8=False)
        print_result(r, show_fig8=False)
        all_results.append(r)

    print()
    print("Targets:                                            13.71  ~100    8.68  40.13")
    print()

    # Phase 2: Top 3 configs with Fig.8
    sorted_results = sorted(all_results, key=lambda x: x["norm_l1_3q"])
    top3 = sorted_results[:3]

    print("=" * 140)
    print("PHASE 2: Top 3 configs with Fig.8 evaluation")
    print("=" * 140)
    print(f"\n{'Config':<48} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'NormL1(3q)':>11} {'Fig8BeH':>8} {'Fig8PoH':>8}")
    print("-" * 120)

    # Re-evaluate top 3 with Fig.8
    for r in top3:
        # Parse label back to config - easier to just re-run with stored params
        # We stored the label, let's find the config
        for gf_mode, margin, gb_mode, gb_factor, label, _ in configs_phase1:
            if label == r["label"]:
                r_full = evaluate_config(gf_mode, margin, gb_mode, gb_factor, label, run_fig8=True)
                print_result(r_full, show_fig8=True)
                break

    print()
    print("Targets:                                            13.71  ~100    8.68  40.13"
          "              ~24%    ~24%")
    print()

    # Final summary
    print("=" * 140)
    print("FINAL SUMMARY (sorted by NormL1 non-qualitative)")
    print("=" * 140)
    for rank, r in enumerate(sorted_results, 1):
        marker = " <-- BEST" if rank == 1 else ""
        fig8_str = ""
        if r.get("fig8_beh") is not None:
            fig8_str = f"  Fig8BeH={r['fig8_beh']:.1f}%  Fig8PoH={r['fig8_poh']:.1f}%"
        print(f"  {rank}. {r['label']:<48} NormL1(3q)={r['norm_l1_3q']:.4f}  "
              f"BeL={r['bel']:.1f}  PoL={r['pol']:.1f}  PoH={r['poh']:.1f}{fig8_str}{marker}")


if __name__ == "__main__":
    main()
