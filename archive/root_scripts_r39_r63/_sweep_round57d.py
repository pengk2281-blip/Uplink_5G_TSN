"""Round 57d: all_fail for heavy + decode_strongest for light.

KEY INSIGHT: decode_strongest limits GB candidates by decoding some collision
CTUs. This keeps PoH_67 low (25-31 vs target 40). Using all_fail for heavy
scenarios maximizes GB candidates, potentially pushing PoH_67 to 35-45.

Scenario-adaptive:
- Light: decode_strongest m=9 (prevents BeL/PoL overshoot)
- Heavy: all_fail (maximizes GB candidates for PoH/BeH)

Combined with gateway_capacity_override for Fig.8 tuning.
"""
from __future__ import annotations

import contextlib
import copy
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
from generate_paper_figures_v2 import _best_transmission_results, _fig8_tsn_flow_from_result
from reproduction.fig910 import simulate_tsn_scheduler as _simulate_tsn_scheduler


def run_fig67_one(distribution, scenario, gf_mode, margin, sic_factor=0.85,
                  num_subframes=500, eval_runs=2, seed=42):
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    sim.params.gf_collision_mode = gf_mode
    sim.params.gf_collision_sinr_margin_db = margin
    sim.params.gb_sic_mode = "partial_sic"
    sim.params.gb_sic_cancellation_factor = sic_factor

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    return improvement_metrics(results, "default", 5)


def _add_arrivals(arrivals, params, transmission_results):
    best = _best_transmission_results(transmission_results)
    for result in best.values():
        tsn_flow = _fig8_tsn_flow_from_result(params, result)
        if tsn_flow is None:
            continue
        entry_slot = int(round(tsn_flow.generation_time / params.slot_duration_ms))
        entry_subframe = entry_slot // params.T_frame
        if 0 <= entry_subframe < len(arrivals):
            arrivals[entry_subframe].append(tsn_flow)


def run_fig8_actual(distribution, scenario, gf_mode, margin, sic_factor, gw_override,
                    num_subframes=300, num_runs=2, seed=42):
    np.random.seed(seed)
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.gf_collision_mode = gf_mode
    params.gf_collision_sinr_margin_db = margin
    params.gb_sic_mode = "partial_sic"
    params.gb_sic_cancellation_factor = sic_factor

    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
    proposed_total = 0
    mcg_total = 0

    for run in range(num_runs):
        np.random.seed(seed + run)
        fg = FlowGenerator(params, channel_model, num_devices, distribution,
                          paper_t_sub(distribution, scenario))
        proposed_arrivals = [[] for _ in range(num_subframes)]
        mcg_arrivals = [[] for _ in range(num_subframes)]

        for sf in range(num_subframes):
            flows_data = fg.generate_flows(sf, num_subframes)
            if not flows_data:
                continue
            devices, flows = zip(*flows_data)
            devices = list(devices)
            flows = list(flows)
            rng_state = np.random.get_state()

            np.random.set_state(rng_state)
            flows_gb = _clone_flows(flows)
            results_gb, _ = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf)
            _add_arrivals(proposed_arrivals, params, results_gb)

            np.random.set_state(rng_state)
            flows_mcg = _clone_flows(flows)
            results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
            _add_arrivals(mcg_arrivals, params, results_mcg)

        prop_copy = [[copy.deepcopy(f) for f in b] for b in proposed_arrivals]
        mcg_copy = [[copy.deepcopy(f) for f in b] for b in mcg_arrivals]

        kw = dict(preserve_arrival_slot=True, carry_gateway_pending=True,
                  aos_priority_order=False)
        if gw_override is not None:
            kw["gateway_capacity_override"] = gw_override
        else:
            kw["gateway_capacity_multiplier"] = 4

        proposed_total += _simulate_tsn_scheduler(params, prop_copy, "aos_cqf", **kw)["success"]
        mcg_total += _simulate_tsn_scheduler(params, mcg_copy, "aos_cqf", **kw)["success"]

    return (proposed_total - mcg_total) / mcg_total * 100 if mcg_total else 0


def main():
    # Format: (light_gf, light_m, light_sic, heavy_gf, heavy_m, heavy_sic, gw, label)
    configs = [
        # Baseline: decode_strongest for both
        ("ds", 9, 0.85, "ds", 9,  0.85, 6,  "L:ds9 H:ds9 s0.85 gw=6 [baseline]"),
        # all_fail for heavy (max GB candidates)
        ("ds", 9, 0.85, "af", 0,  0.85, 12, "L:ds9 H:af s0.85 gw=12"),
        ("ds", 9, 0.85, "af", 0,  0.85, 9,  "L:ds9 H:af s0.85 gw=9"),
        ("ds", 9, 0.85, "af", 0,  0.85, 7,  "L:ds9 H:af s0.85 gw=7"),
        ("ds", 9, 0.85, "af", 0,  0.95, 9,  "L:ds9 H:af s0.95 gw=9"),
        ("ds", 9, 0.85, "af", 0,  0.95, 7,  "L:ds9 H:af s0.95 gw=7"),
        # full_sic for heavy (all collision CTU decoded, strongest first)
        ("ds", 9, 0.85, "fs", 0,  0.85, 12, "L:ds9 H:fs s0.85 gw=12"),
    ]

    print("=" * 150)
    print("Round 57d: all_fail Heavy + decode_strongest Light (static, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 PoH_88=23.3 BeH_88=24.9")
    print("ds=decode_strongest, af=all_fail, fs=full_sic")
    print("=" * 150)
    print(f"\n{'Config':<40} {'BeL':>6} {'PoL':>6} {'PoH_67':>7} {'PoH_88':>7} "
          f"{'BeH_67':>7} {'BeH_88':>7} {'score':>7}")
    print("-" * 120)
    sys.stdout.flush()

    for lg, lm, ls, hg, hm, hs, gw, label in configs:
        # Fig.6/7: light with light params, heavy with heavy params
        bel_m = run_fig67_one("beta", "light", lg, lm, ls)
        pol_m = run_fig67_one("poisson", "light", lg, lm, ls)
        beh_m = run_fig67_one("beta", "heavy", hg, hm, hs)
        poh_m = run_fig67_one("poisson", "heavy", hg, hm, hs)

        bel = float(bel_m[str(PAPER_TARGETS[("beta","light")]["metric"])])
        pol = float(pol_m[str(PAPER_TARGETS[("poisson","light")]["metric"])])
        beh = float(beh_m[str(PAPER_TARGETS[("beta","heavy")]["metric"])])
        poh = float(poh_m[str(PAPER_TARGETS[("poisson","heavy")]["metric"])])

        # Fig.8: heavy only
        fig8_poh = run_fig8_actual("poisson", "heavy", hg, hm, hs, gw)
        fig8_beh = run_fig8_actual("beta", "heavy", hg, hm, hs, gw)

        score = (abs(bel - 13.71) / 13.71 + abs(pol - 8.68) / 8.68
                 + abs(poh - 40.13) / 40.13
                 + abs(fig8_poh - 23.3) / 23.3 + abs(fig8_beh - 24.9) / 24.9)

        print(f"{label:<40} {bel:>6.2f} {pol:>6.2f} {poh:>7.2f} {fig8_poh:>7.1f} "
              f"{beh:>7.2f} {fig8_beh:>7.1f} {score:>7.4f}")
        sys.stdout.flush()

    print()
    print("Paper targets:                            13.71   8.68   40.13   23.3          24.9")


if __name__ == "__main__":
    main()
