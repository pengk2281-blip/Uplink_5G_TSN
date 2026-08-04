"""Round 57 fast: Targeted TSN delay × margin sweep.

Tests the hypothesis that tsn_processing_delay_per_hop can decouple
Fig.8 (E2E) from Fig.6/7 (5G-side) because Fig.8's _simulate_tsn_scheduler
has additional CQF alignment + queue overflow filtering.

Only 4 key configs, heavy scenarios only, reduced subframes for speed.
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


def run_fig67_one(distribution, scenario, margin, tsn_delay,
                  num_subframes=500, eval_runs=2, seed=42):
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    sim.params.gf_collision_mode = "decode_strongest"
    sim.params.gf_collision_sinr_margin_db = margin
    sim.params.gb_sic_mode = "partial_sic"
    sim.params.gb_sic_cancellation_factor = 0.85
    sim.params.tsn_processing_delay_per_hop = tsn_delay

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    return improvement_metrics(results, "default", 5)


def _e2e_count(flows, results, params, tsn_delay_per_hop=0.0):
    """E2E count: 5G latency + TSN delay (hops*(1+delay)) + CQF alignment (1 slot)."""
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
        # AoS+CQF: no extra CQF alignment (AoS saves 1 slot, CQF pays 1 slot, net 0)
        # But _simulate_tsn_scheduler always adds cqf_alignment_slots=1 for all schedulers
        total_latency_ms = (result.latency_slots + tsn_delay_slots + 1) * params.slot_duration_ms
        if total_latency_ms <= flow.deadline:
            ok += 1
    return ok


def run_fig8_one(distribution, scenario, margin, tsn_delay,
                 num_subframes=300, num_runs=2, seed=42):
    np.random.seed(seed)
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.gf_collision_mode = "decode_strongest"
    params.gf_collision_sinr_margin_db = margin
    params.gb_sic_mode = "partial_sic"
    params.gb_sic_cancellation_factor = 0.85
    params.tsn_processing_delay_per_hop = tsn_delay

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

            np.random.set_state(rng_state)
            flows_gb = _clone_flows(flows)
            results_gb, _ = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf)
            proposed_total += _e2e_count(flows_gb, results_gb, params, tsn_delay)

            np.random.set_state(rng_state)
            flows_mcg = _clone_flows(flows)
            results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
            mcg_total += _e2e_count(flows_mcg, results_mcg, params, tsn_delay)

    improvement = (proposed_total - mcg_total) / mcg_total * 100 if mcg_total else 0
    return improvement


def main():
    configs = [
        # (margin, tsn_delay, label)
        (7,  0.0, "m=7 tsn=0.0 [current baseline]"),
        (9,  0.0, "m=9 tsn=0.0 [margin only]"),
        (9,  0.2, "m=9 tsn=0.2 [margin+tsn]"),
        (11, 0.2, "m=11 tsn=0.2 [higher margin+tsn]"),
        (11, 0.4, "m=11 tsn=0.4 [higher margin+more tsn]"),
        (13, 0.4, "m=13 tsn=0.4 [max margin+tsn]"),
    ]

    print("=" * 130)
    print("Round 57 Fast: TSN Delay × Margin (static, -132 dBm, 500sf×2r Fig67, 300sf×2r Fig8)")
    print("Targets: PoH=40.13%, Fig8PoH≈23.3%, Fig8BeH≈24.9%, BeL=13.71, PoL=8.68")
    print("=" * 130)
    print(f"\n{'Config':<40} {'BeL':>6} {'PoL':>6} {'PoH_67':>7} {'PoH_88':>7} {'ratio':>6} "
          f"{'BeH_67':>7} {'BeH_88':>7} {'ratio':>6}")
    print("-" * 110)
    sys.stdout.flush()

    for margin, tsn_delay, label in configs:
        # Fig.6/7: all 4 scenarios
        vals = {}
        for (dist, scen), spec in PAPER_TARGETS.items():
            m = run_fig67_one(dist, scen, margin, tsn_delay)
            vals[f"{dist}_{scen}"] = float(m[str(spec["metric"])])

        # Fig.8: heavy only
        fig8_poh = run_fig8_one("poisson", "heavy", margin, tsn_delay)
        fig8_beh = run_fig8_one("beta", "heavy", margin, tsn_delay)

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
    print("Key: ratio = Fig8/Fig67. Paper ratio ≈ 0.6 (24/40). If ratio < 0.6, TSN delay")
    print("successfully decouples Fig8 from Fig67.")


if __name__ == "__main__":
    main()
