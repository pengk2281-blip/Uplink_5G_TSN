"""Round 62: Diagnostic - GF/GB statistics for each (distribution, scenario).

R61 found: BeH and PoH are strongly coupled. Any mechanism increasing BeH
also increases PoH. The paper achieves BeH≈100 AND PoH≈40 simultaneously.

Hypothesis: paper's heavy_beta produces MORE collisions (more GB candidates)
than heavy_poisson, naturally decoupling BeH and PoH.

This diagnostic reports per-scenario:
1. GF success/collision/sinr failure counts
2. GB candidate volume (after filter)
3. GB attempted/success/failed counts
4. GB capacity utilization (attempted vs capacity)
5. GB success rate (success/attempted)

R59 config: Light(all p1.25 ds9 f0.85) Heavy(co p4.0 af f0.80)
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices


def run_diagnostic(distribution, scenario, num_subframes=500, seed=42):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    # R59 config
    sim.params.gb_sic_mode = "partial_sic"
    if scenario == "light":
        sim.params.gf_collision_mode = "decode_strongest"
        sim.params.gf_collision_sinr_margin_db = 9.0
        sim.params.gb_sic_cancellation_factor = 0.85
        sim.params.gb_failure_filter = "all"
        sim.params.gb_polling_ctus_per_reserved_slot = 1.25
    else:
        sim.params.gf_collision_mode = "all_fail"
        sim.params.gf_collision_sinr_margin_db = 0.0
        sim.params.gb_sic_cancellation_factor = 0.80
        sim.params.gb_failure_filter = "collision_only"
        sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    from cmappo_v3 import CMAPPOAgent, PPOConfig
    model_path = Path("models") / f"cmappo_{scenario}_{distribution}.pt"
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison_with_agent(
            agent, num_runs=3, success_metric="deadline_satisfied",
        )

    # Extract diagnostics from results
    diag = results.get("diagnostics", {})

    agg = {}
    for key in ["gf_success", "gf_failed", "gf_collision_failed", "gf_sinr_failed",
                "gb_candidate_failed", "gb_attempted", "gb_success", "gb_failed"]:
        agg[key] = diag.get(key, 0) / 3  # average across 3 runs

    # Also get flow counts
    flow_counts = results.get("flow_counts_avg", [0] * num_subframes)
    total_flows = sum(flow_counts)

    return agg, total_flows


def main():
    print("=" * 140)
    print("Round 62: Diagnostic - GF/GB Statistics (500sf x 3runs, R59 config)")
    print("Goal: Identify why BeH and PoH are coupled")
    print("R59: BeL=14.58 PoL=8.89 PoH=42.60 BeH=74.50 (500sf)")
    print("=" * 140)

    configs = [
        ("beta", "light", "BeL"),
        ("poisson", "light", "PoL"),
        ("beta", "heavy", "BeH"),
        ("poisson", "heavy", "PoH"),
    ]

    print(f"\n{'Label':<8} {'Dist':<8} {'Scenario':<8} {'Flows':>8} "
          f"{'GF_Suc':>8} {'GF_Fail':>8} {'GF_Col':>8} {'GF_SINR':>8} "
          f"{'GB_Cand':>8} {'GB_Attempt':>10} {'GB_Suc':>8} {'GB_Fail':>8} "
          f"{'GB_Rate':>8} {'Col%':>7} {'Cand%':>7} {'CapUtil':>8}")
    print("-" * 165)
    sys.stdout.flush()

    for dist, scenario, label in configs:
        agg, total_flows = run_diagnostic(dist, scenario)

        gf_total = agg["gf_success"] + agg["gf_failed"]
        col_pct = (agg["gf_collision_failed"] / gf_total * 100) if gf_total > 0 else 0
        cand_pct = (agg["gb_candidate_failed"] / gf_total * 100) if gf_total > 0 else 0
        gb_rate = (agg["gb_success"] / agg["gb_attempted"] * 100) if agg["gb_attempted"] > 0 else 0
        cap_util = (agg["gb_attempted"] / agg["gb_candidate_failed"] * 100) if agg["gb_candidate_failed"] > 0 else 0

        print(f"{label:<8} {dist:<8} {scenario:<8} {total_flows:>8.0f} "
              f"{agg['gf_success']:>8.0f} {agg['gf_failed']:>8.0f} "
              f"{agg['gf_collision_failed']:>8.0f} {agg['gf_sinr_failed']:>8.0f} "
              f"{agg['gb_candidate_failed']:>8.0f} {agg['gb_attempted']:>10.0f} "
              f"{agg['gb_success']:>8.0f} {agg['gb_failed']:>8.0f} "
              f"{gb_rate:>7.1f}% {col_pct:>6.1f}% {cand_pct:>6.1f}% {cap_util:>7.1f}%")
        sys.stdout.flush()

    print()
    print("Column definitions:")
    print("  GF_Suc/GF_Fail    : GF transmission success/failure count")
    print("  GF_Col/GF_SINR    : GF failures by reason (collision vs SINR)")
    print("  GB_Cand           : GF failures that became GB candidates (after filter)")
    print("  GB_Attempt        : GB candidates that were actually polled (within capacity)")
    print("  GB_Suc/GB_Fail    : GB retransmission success/failure")
    print("  GB_Rate           : GB success rate = GB_Suc / GB_Attempt")
    print("  Col%              : Collision failure rate = GF_Col / (GF_Suc + GF_Fail)")
    print("  Cand%             : GB candidate rate = GB_Cand / (GF_Suc + GF_Fail)")
    print("  CapUtil           : Capacity utilization = GB_Attempt / GB_Cand (how many candidates were served)")


if __name__ == "__main__":
    main()
