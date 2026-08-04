"""Round 57: TSN processing delay × SINR margin sweep.

Key insight from Round 56b analysis:
- Simplified sweep's Fig.8 (5G-side success only) does NOT match actual Fig.8
  (which includes TSN scheduler with CQF alignment, queue overflow, gateway capacity).
- Round 54 actual Fig.8 (agent track): heavy_beta +64.47%, heavy_poisson +49.04%
  vs simplified sweep Fig.8: 25.0%, 23.4% — VASTLY different.
- The paper's Fig.8/Fig.6-7 ratio ≈ 24/40 = 0.6, but our model's ratio ≈ 49/49 = 1.0.
  This means our TSN filtering is too weak.

Strategy:
- Increase margin (7→9→11→13) to raise PoH (currently undershooting at 23 vs target 40)
- Increase tsn_processing_delay_per_hop (0.0→0.1→0.2→0.3) to add TSN filtering
  that disproportionately affects Fig.8 (via CQF alignment + queue overflow in
  _simulate_tsn_scheduler) vs Fig.6/7 (simple calculate_tsn_delay)
- Goal: find config where PoH ≈ 30-40% AND Fig8PoH ≈ 23%

This sweep uses:
- Fig.6/7: run_5g_side_comparison (includes calculate_tsn_delay)
- Fig.8: _paper_e2e_count with tsn_processing_delay_per_hop (includes TSN delay)
  PLUS CQF alignment slot (1 slot) to approximate _simulate_tsn_scheduler filtering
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


def run_fig67_one(distribution, scenario, gf_mode, margin_db=0.0,
                  gb_sic_mode="partial_sic", gb_factor=0.85,
                  tsn_delay_per_hop=0.0,
                  num_subframes=1000, eval_runs=3, seed=42):
    """Fig.6/7 evaluation: 5G-side success with TSN deadline check."""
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
    sim.params.tsn_processing_delay_per_hop = tsn_delay_per_hop

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    metrics = improvement_metrics(results, "default", 5)
    return metrics


def _e2e_count_with_tsn(flows, results, params, scheduler="aos_cqf",
                        tsn_delay_per_hop=0.0, cqf_alignment_slots=1):
    """E2E success count with configurable TSN delay + CQF alignment.

    Approximates _simulate_tsn_scheduler's deadline check:
      total_latency = 5G_latency + hops*(1+delay_per_hop) + cqf_alignment
    """
    best = {}
    for result in results:
        if not result.success:
            continue
        current = best.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            best[result.flow_id] = result

    flow_by_id = {flow.flow_id: flow for flow in flows}
    for result in best.values():
        snapshot = getattr(result, "flow_snapshot", None)
        if snapshot is not None and result.flow_id not in flow_by_id:
            flow_by_id[result.flow_id] = snapshot

    ok = 0
    for flow_id, result in best.items():
        flow = flow_by_id.get(flow_id)
        if flow is None:
            continue
        hop_count = max(1, int(flow.hop_count or 1))
        tsn_delay_slots = hop_count * (1.0 + tsn_delay_per_hop)
        # AoS+CQF saves 1 slot (gate alignment), but CQF pays 1 slot alignment
        # Net: same for aos_cqf; CQF pays extra 1 slot
        if scheduler == "aos_cqf":
            total_latency_ms = (result.latency_slots + tsn_delay_slots) * params.slot_duration_ms
        else:  # plain CQF
            total_latency_ms = (result.latency_slots + tsn_delay_slots + cqf_alignment_slots) * params.slot_duration_ms
        if total_latency_ms <= flow.deadline:
            ok += 1
    return ok


def run_fig8_one(distribution, scenario, gf_mode, margin_db=0.0,
                 gb_sic_mode="partial_sic", gb_factor=0.85,
                 tsn_delay_per_hop=0.0,
                 num_subframes=500, num_runs=3, seed=42):
    """Fig.8 evaluation: E2E success with TSN delay + CQF alignment."""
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
    params.tsn_processing_delay_per_hop = tsn_delay_per_hop

    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)

    proposed_total = 0
    mcg_total = 0

    for run in range(num_runs):
        np.random.seed(seed + run)
        fg = FlowGenerator(params, channel_model, num_devices, distribution,
                          paper_t_sub(distribution, scenario))

        for sf in range(num_subframes):
            flows_data = fg.generate_flows(sf, num_subframes)
            if not flows_data:
                continue
            devices, flows = zip(*flows_data)
            devices = list(devices)
            flows = list(flows)

            rng_state = np.random.get_state()

            # Proposed (gb_enhanced) with AoS+CQF scheduler
            np.random.set_state(rng_state)
            flows_gb = _clone_flows(flows)
            results_gb, _ = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf)
            proposed_total += _e2e_count_with_tsn(flows_gb, results_gb, params,
                                                   "aos_cqf", tsn_delay_per_hop)

            # MCG (no GB) with AoS+CQF scheduler
            np.random.set_state(rng_state)
            flows_mcg = _clone_flows(flows)
            results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
            mcg_total += _e2e_count_with_tsn(flows_mcg, results_mcg, params,
                                              "aos_cqf", tsn_delay_per_hop)

    improvement = (proposed_total - mcg_total) / mcg_total * 100 if mcg_total else 0
    return improvement


def main():
    # Sweep margin × tsn_delay_per_hop for heavy scenarios (the problem cases)
    margins = [7, 9, 11, 13]
    tsn_delays = [0.0, 0.1, 0.2, 0.3]

    print("=" * 140)
    print("Round 57: TSN Delay × SINR Margin Sweep (static track, -132 dBm)")
    print("Paper targets: PoH=40.13%, Fig.8 heavy_poisson≈23.3%, Fig.8 heavy_beta≈24.9%")
    print("Key: find config where PoH≈30-40% AND Fig8PoH≈23%")
    print("=" * 140)

    # Focus on heavy scenarios (light is near-perfect already)
    print(f"\n{'Margin':>6} {'TSN_d':>6} | {'PoH_67':>7} {'PoH_88':>7} {'ratio':>6} | "
          f"{'BeH_67':>7} {'BeH_88':>7} {'ratio':>6} | {'BeL':>6} {'PoL':>6}")
    print("-" * 120)

    results_list = []
    for margin in margins:
        for tsn_delay in tsn_delays:
            # Fig.6/7 metrics (all 4 scenarios)
            values_67 = {}
            for (distribution, scenario), spec in PAPER_TARGETS.items():
                metrics = run_fig67_one(distribution, scenario, "decode_strongest",
                                        margin, "partial_sic", 0.85, tsn_delay,
                                        eval_runs=3)
                metric_name = str(spec["metric"])
                values_67[f"{distribution}_{scenario}"] = float(metrics[metric_name])

            # Fig.8 metrics (heavy only — the problem cases)
            fig8_poh = run_fig8_one("poisson", "heavy", "decode_strongest",
                                    margin, "partial_sic", 0.85, tsn_delay,
                                    num_subframes=500, num_runs=3)
            fig8_beh = run_fig8_one("beta", "heavy", "decode_strongest",
                                    margin, "partial_sic", 0.85, tsn_delay,
                                    num_subframes=500, num_runs=3)

            poh_67 = values_67["poisson_heavy"]
            beh_67 = values_67["beta_heavy"]
            poh_ratio = fig8_poh / poh_67 if poh_67 else 0
            beh_ratio = fig8_beh / beh_67 if beh_67 else 0

            bel = values_67["beta_light"]
            pol = values_67["poisson_light"]

            print(f"{margin:>6} {tsn_delay:>6.1f} | {poh_67:>7.2f} {fig8_poh:>7.1f} {poh_ratio:>6.2f} | "
                  f"{beh_67:>7.2f} {fig8_beh:>7.1f} {beh_ratio:>6.2f} | {bel:>6.2f} {pol:>6.2f}")

            results_list.append({
                "margin": margin, "tsn_delay": tsn_delay,
                "poh_67": poh_67, "fig8_poh": fig8_poh, "poh_ratio": poh_ratio,
                "beh_67": beh_67, "fig8_beh": fig8_beh, "beh_ratio": beh_ratio,
                "bel": bel, "pol": pol,
            })

    print()
    print("Targets:                40.13          23.3              ~100   24.9")
    print()

    # Combined score: minimize distance to all targets
    print("=" * 140)
    print("SUMMARY (sorted by combined score = |PoH-40|/40 + |Fig8PoH-23|/23 + |Fig8BeH-25|/25 + |BeL-13.7|/13.7 + |PoL-8.7|/8.7)")
    print("=" * 140)
    for r in results_list:
        score = (abs(r["poh_67"] - 40.13) / 40.13
                 + abs(r["fig8_poh"] - 23.3) / 23.3
                 + abs(r["fig8_beh"] - 24.9) / 24.9
                 + abs(r["bel"] - 13.71) / 13.71
                 + abs(r["pol"] - 8.68) / 8.68)
        r["score"] = score

    sorted_results = sorted(results_list, key=lambda x: x["score"])
    for rank, r in enumerate(sorted_results, 1):
        marker = " <-- BEST" if rank <= 3 else ""
        print(f"  {rank}. m={r['margin']} tsn_d={r['tsn_delay']:.1f}  "
              f"PoH={r['poh_67']:.1f}(fig8={r['fig8_poh']:.1f},r={r['poh_ratio']:.2f})  "
              f"BeH={r['beh_67']:.1f}(fig8={r['fig8_beh']:.1f},r={r['beh_ratio']:.2f})  "
              f"BeL={r['bel']:.1f} PoL={r['pol']:.1f}  score={r['score']:.4f}{marker}")


if __name__ == "__main__":
    main()
