"""Round 59b: Finer polling sweep around best R59 config.

R59 findings:
- L:all p2.0 H:all p4.0 gives 3q=0.5958 (31% improvement over R58)
- Polling is the dominant lever for light scenarios
- Linear relationship: each +1.0 polling → +0.87 BeL, +0.60 PoL
- collision_only too aggressive (BeL→10, PoL→4)

This sweep tests finer polling values:
- Light: p1.0, p1.5, p2.0, p2.5 (find optimal light polling)
- Heavy: p4.0, p5.0, p6.0 (find optimal heavy polling)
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


def run_fig67_agent(distribution, scenario, sic_factor, margin=7.0,
                    gf_mode="decode_strongest", gb_failure_filter="all",
                    polling=4.0, num_subframes=500, eval_runs=3, seed=42):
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
    sim.params.gb_sic_mode = "partial_sic"
    sim.params.gb_sic_cancellation_factor = sic_factor
    sim.params.gf_collision_mode = gf_mode
    sim.params.gf_collision_sinr_margin_db = margin
    sim.params.gb_failure_filter = gb_failure_filter
    sim.params.gb_polling_ctus_per_reserved_slot = polling
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    from cmappo_v3 import CMAPPOAgent, PPOConfig
    model_path = Path("models") / f"cmappo_{scenario}_{distribution}.pt"
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison_with_agent(
            agent, num_runs=eval_runs, success_metric="deadline_satisfied",
        )
    return improvement_metrics(results, "default", 5)


def eval_config(label, light_polling, heavy_polling,
                light_filter="all", heavy_filter="all",
                light_mode="decode_strongest", light_margin=9.0, light_sic=0.85,
                heavy_mode="all_fail", heavy_margin=0.0, heavy_sic=0.80):
    """Evaluate a single configuration."""
    bel_m = run_fig67_agent("beta", "light", light_sic, light_margin, light_mode,
                            light_filter, light_polling)
    pol_m = run_fig67_agent("poisson", "light", light_sic, light_margin, light_mode,
                            light_filter, light_polling)
    beh_m = run_fig67_agent("beta", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            heavy_filter, heavy_polling)
    poh_m = run_fig67_agent("poisson", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            heavy_filter, heavy_polling)

    bel = float(bel_m[str(PAPER_TARGETS[("beta","light")]["metric"])])
    pol = float(pol_m[str(PAPER_TARGETS[("poisson","light")]["metric"])])
    beh = float(beh_m[str(PAPER_TARGETS[("beta","heavy")]["metric"])])
    poh = float(poh_m[str(PAPER_TARGETS[("poisson","heavy")]["metric"])])

    bel_e = (bel - 13.71) / 13.71
    pol_e = (pol - 8.68) / 8.68
    poh_e = (poh - 40.13) / 40.13
    beh_e = (beh - 100.0) / 100.0
    score_4q = abs(bel_e) + abs(pol_e) + abs(poh_e) + abs(beh_e)
    score_3q = abs(bel_e) + abs(pol_e) + abs(poh_e)

    print(f"{label:<40} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
          f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} "
          f"{score_3q:>7.4f} {score_4q:>7.4f}")
    sys.stdout.flush()
    return bel, pol, poh, beh


def main():
    print("=" * 150)
    print("Round 59b: Finer Polling Sweep (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R59 best: L:all p2.0 H:all p4.0 | 3q=0.5958 4q=0.8708")
    print("=" * 150)
    print(f"\n{'Config':<40} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 145)
    sys.stdout.flush()

    # --- Light polling sweep (heavy fixed at p4.0) ---
    eval_config("L:all p1.0 H:all p4.0", 1.0, 4.0)
    eval_config("L:all p1.5 H:all p4.0", 1.5, 4.0)
    eval_config("L:all p2.0 H:all p4.0", 2.0, 4.0)
    eval_config("L:all p2.5 H:all p4.0", 2.5, 4.0)

    # --- Heavy polling sweep (light fixed at p2.0) ---
    eval_config("L:all p2.0 H:all p4.5", 2.0, 4.5)
    eval_config("L:all p2.0 H:all p5.0", 2.0, 5.0)
    eval_config("L:all p2.0 H:all p6.0", 2.0, 6.0)

    # --- Best light + best heavy combinations ---
    eval_config("L:all p1.0 H:all p5.0", 1.0, 5.0)
    eval_config("L:all p1.0 H:all p6.0", 1.0, 6.0)
    eval_config("L:all p1.5 H:all p5.0", 1.5, 5.0)
    eval_config("L:all p1.5 H:all p6.0", 1.5, 6.0)

    # --- collision_only with higher polling (compensate for filter) ---
    eval_config("L:co p6.0 H:all p4.0", 6.0, 4.0, "collision_only", "all")
    eval_config("L:co p8.0 H:all p4.0", 8.0, 4.0, "collision_only", "all")
    eval_config("L:co p6.0 H:all p6.0", 6.0, 6.0, "collision_only", "all")
    eval_config("L:co p8.0 H:all p6.0", 8.0, 6.0, "collision_only", "all")

    print()
    print("Paper targets:                          13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
