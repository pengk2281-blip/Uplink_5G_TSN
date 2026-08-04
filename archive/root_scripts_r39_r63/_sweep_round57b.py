"""Round 57b: Actual Fig.8 TSN scheduler sweep with gateway_capacity_multiplier.

Key insight from R57: simplified _e2e_count doesn't capture TSN queue overflow
filtering. The actual _simulate_tsn_scheduler (used by generate_paper_figures_v2.py)
includes:
  - CQF alignment delay (1 slot)
  - Queue overflow (tsn_queue_size=3)
  - Gateway capacity (gateway_capacity_multiplier)
These create additional filtering that reduces Fig.8 below Fig.6/7.

The gateway_capacity_multiplier is Fig.8-ONLY (not in Fig.6/7's calculate_tsn_delay).
This is the decoupling mechanism: reduce gateway capacity → more TSN filtering →
lower Fig.8 without affecting Fig.6/7.

Paper ratio Fig.8/Fig.6-7 ≈ 24/40 = 0.6.
Our R57 ratio ≈ 0.92 (too high, TSN filtering too weak).

Strategy: sweep gateway_capacity_multiplier (1-4) × margin (7-11) to find
config where PoH≈30-40% AND Fig8PoH≈23%.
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

# Import actual Fig.8 TSN scheduler functions
from generate_paper_figures_v2 import (
    _best_transmission_results,
    _fig8_tsn_flow_from_result,
)
from reproduction.fig910 import simulate_tsn_scheduler as _simulate_tsn_scheduler


def run_fig67_one(distribution, scenario, margin,
                  num_subframes=500, eval_runs=2, seed=42):
    """Fig.6/7: 5G-side success with simple TSN deadline check."""
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    sim.params.gf_collision_mode = "decode_strongest"
    sim.params.gf_collision_sinr_margin_db = margin
    sim.params.gb_sic_mode = "partial_sic"
    sim.params.gb_sic_cancellation_factor = 0.85

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    return improvement_metrics(results, "default", 5)


def run_fig8_actual(distribution, scenario, margin, gateway_cap,
                    num_subframes=300, num_runs=2, seed=42):
    """Fig.8: E2E success using actual _simulate_tsn_scheduler."""
    np.random.seed(seed)
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.gf_collision_mode = "decode_strongest"
    params.gf_collision_sinr_margin_db = margin
    params.gb_sic_mode = "partial_sic"
    params.gb_sic_cancellation_factor = 0.85

    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)

    proposed_total = 0
    mcg_total = 0

    for run in range(num_runs):
        np.random.seed(seed + run)
        fg = FlowGenerator(params, channel_model, num_devices, distribution,
                          paper_t_sub(distribution, scenario))

        # Collect TSN arrivals per subframe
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

            # Proposed (gb_enhanced)
            np.random.set_state(rng_state)
            flows_gb = _clone_flows(flows)
            results_gb, _ = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf)
            _add_arrivals(proposed_arrivals, params, results_gb)

            # MCG (no GB)
            np.random.set_state(rng_state)
            flows_mcg = _clone_flows(flows)
            results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
            _add_arrivals(mcg_arrivals, params, results_mcg)

        # Run TSN scheduler with specified gateway capacity
        proposed_arrivals_copy = [[copy.deepcopy(f) for f in batch] for batch in proposed_arrivals]
        mcg_arrivals_copy = [[copy.deepcopy(f) for f in batch] for batch in mcg_arrivals]

        proposed_success = _simulate_tsn_scheduler(
            params, proposed_arrivals_copy,
            "aos_cqf",
            preserve_arrival_slot=True,
            carry_gateway_pending=True,
            aos_priority_order=False,
            gateway_capacity_multiplier=gateway_cap,
        )["success"]

        mcg_success = _simulate_tsn_scheduler(
            params, mcg_arrivals_copy,
            "aos_cqf",
            preserve_arrival_slot=True,
            carry_gateway_pending=True,
            aos_priority_order=False,
            gateway_capacity_multiplier=gateway_cap,
        )["success"]

        proposed_total += proposed_success
        mcg_total += mcg_success

    improvement = (proposed_total - mcg_total) / mcg_total * 100 if mcg_total else 0
    return improvement


def _add_arrivals(arrivals, params, transmission_results):
    """Convert 5G transmission results to TSN arrivals."""
    best = _best_transmission_results(transmission_results)
    for result in best.values():
        tsn_flow = _fig8_tsn_flow_from_result(params, result)
        if tsn_flow is None:
            continue
        entry_slot = int(round(tsn_flow.generation_time / params.slot_duration_ms))
        entry_subframe = entry_slot // params.T_frame
        if 0 <= entry_subframe < len(arrivals):
            arrivals[entry_subframe].append(tsn_flow)


def main():
    configs = [
        # (margin, gateway_cap, label)
        (7,  4, "m=7 cap=4 [current default]"),
        (7,  2, "m=7 cap=2 [tighter gateway]"),
        (7,  1, "m=7 cap=1 [tightest gateway]"),
        (9,  4, "m=9 cap=4 [more GB candidates]"),
        (9,  2, "m=9 cap=2 [more GB + tighter TSN]"),
        (9,  1, "m=9 cap=1 [more GB + tightest TSN]"),
        (11, 2, "m=11 cap=2 [max GB + tighter TSN]"),
        (11, 1, "m=11 cap=1 [max GB + tightest TSN]"),
    ]

    print("=" * 140)
    print("Round 57b: Actual Fig.8 TSN Scheduler × Margin (static, -132 dBm)")
    print("Paper targets: PoH=40.13%, Fig8PoH≈23.3%, Fig8BeH≈24.9%, BeL=13.71, PoL=8.68")
    print("Paper ratio Fig8/Fig67 ≈ 0.6 (24/40)")
    print("=" * 140)
    print(f"\n{'Config':<40} {'BeL':>6} {'PoL':>6} {'PoH_67':>7} {'PoH_88':>7} {'ratio':>6} "
          f"{'BeH_67':>7} {'BeH_88':>7} {'ratio':>6}")
    print("-" * 120)
    sys.stdout.flush()

    for margin, gw_cap, label in configs:
        # Fig.6/7: all 4 scenarios
        vals = {}
        for (dist, scen), spec in PAPER_TARGETS.items():
            m = run_fig67_one(dist, scen, margin)
            vals[f"{dist}_{scen}"] = float(m[str(spec["metric"])])

        # Fig.8: heavy only (the problem cases)
        fig8_poh = run_fig8_actual("poisson", "heavy", margin, gw_cap)
        fig8_beh = run_fig8_actual("beta", "heavy", margin, gw_cap)

        poh = vals["poisson_heavy"]
        beh = vals["beta_heavy"]
        poh_r = fig8_poh / poh if poh else 0
        beh_r = fig8_beh / beh if beh else 0

        print(f"{label:<40} {vals['beta_light']:>6.2f} {vals['poisson_light']:>6.2f} "
              f"{poh:>7.2f} {fig8_poh:>7.1f} {poh_r:>6.2f} {beh:>7.2f} {fig8_beh:>7.1f} {beh_r:>6.2f}")
        sys.stdout.flush()

    print()
    print("Paper targets:                          13.71   8.68   40.13   23.3          ~100   24.9")
    print()
    print("Key: ratio = Fig8/Fig67. Paper ratio ≈ 0.6. Lower gateway_cap → lower ratio.")


if __name__ == "__main__":
    main()
