"""Round 56b: Fine-grained margin sweep (7, 9, 11) + Fig.8.

Round 56 showed non-monotonic BeL behavior across margins:
  m=6: BeL=12.57, PoH=22.70, Fig8=25.6%
  m=8: BeL=7.39,  PoH=26.14
  m=10: BeL=26.42, PoH=29.53
  m=12: BeL=16.56, PoH=33.11, Fig8=37.0%

Test intermediate margins to find a potential sweet spot where both
Fig.6/7 PoH and Fig.8 are acceptable. Use 5 runs for stability.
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
                  num_subframes=1000, eval_runs=5, seed=42):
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
                 num_subframes=500, num_runs=3, seed=42):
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


def main():
    configs = [
        # (margin, gb_sic_mode, gb_factor, label)
        (7,  "full_sic",    1.0,  "ds m=7 + full_sic"),
        (9,  "full_sic",    1.0,  "ds m=9 + full_sic"),
        (11, "full_sic",    1.0,  "ds m=11 + full_sic"),
        (7,  "partial_sic", 0.85, "ds m=7 + partial(0.85)"),
        (9,  "partial_sic", 0.85, "ds m=9 + partial(0.85)"),
        (11, "partial_sic", 0.85, "ds m=11 + partial(0.85)"),
        # Reference points
        (6,  "full_sic",    1.0,  "ds m=6 + full_sic [R55b ref]"),
        (12, "full_sic",    1.0,  "ds m=12 + full_sic [R56 ref]"),
    ]

    print("=" * 140)
    print("Round 56b: Fine-grained Margin Sweep (static track, -132 dBm, 1000sf x 5 runs)")
    print("Paper targets: BeL=13.71, BeH=~100, PoL=8.68, PoH=40.13, Fig.8 heavy~24%")
    print("=" * 140)

    print(f"\n{'Config':<40} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'NormL1(3q)':>11} {'Fig8BeH':>8} {'Fig8PoH':>8}")
    print("-" * 120)

    results_list = []
    for margin, gb_mode, gb_factor, label in configs:
        norm_l1_values = []
        values = {}
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            metrics = run_fig67_one(distribution, scenario, "decode_strongest", margin,
                                    gb_mode, gb_factor, eval_runs=5)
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

        fig8_beh = run_fig8_one("beta", "heavy", "decode_strongest", margin, gb_mode, gb_factor)
        fig8_poh = run_fig8_one("poisson", "heavy", "decode_strongest", margin, gb_mode, gb_factor)

        print(f"{label:<40} {bel:>7.2f} {beh:>7.2f} {pol:>7.2f} {poh:>7.2f} "
              f"{norm_l1_non_qual:>11.4f} {fig8_beh:>7.1f}% {fig8_poh:>7.1f}%")

        results_list.append({
            "label": label, "bel": bel, "beh": beh, "pol": pol, "poh": poh,
            "norm_l1_3q": norm_l1_non_qual, "fig8_beh": fig8_beh, "fig8_poh": fig8_poh,
        })

    print()
    print("Targets:                                    13.71  ~100    8.68  40.13"
          "              ~24%    ~24%")
    print()

    # Summary with combined score (NormL1 + Fig.8 error)
    print("=" * 140)
    print("SUMMARY (sorted by combined score = NormL1(3q) + Fig8_err/100)")
    print("=" * 140)
    for r in results_list:
        fig8_err = abs(r["fig8_beh"] - 24.9) + abs(r["fig8_poh"] - 23.3)
        r["combined_score"] = r["norm_l1_3q"] + fig8_err / 100.0

    sorted_results = sorted(results_list, key=lambda x: x["combined_score"])
    for rank, r in enumerate(sorted_results, 1):
        marker = " <-- BEST" if rank == 1 else ""
        print(f"  {rank}. {r['label']:<40} NormL1={r['norm_l1_3q']:.4f}  "
              f"Fig8BeH={r['fig8_beh']:.1f}%  Fig8PoH={r['fig8_poh']:.1f}%  "
              f"combined={r['combined_score']:.4f}  "
              f"(BeL={r['bel']:.1f} PoL={r['pol']:.1f} PoH={r['poh']:.1f}){marker}")


if __name__ == "__main__":
    main()
