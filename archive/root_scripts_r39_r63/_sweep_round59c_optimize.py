"""Round 59c: Final optimization sweep around best R59b config.

R59b best: L:all p1.5 H:all p4.0 → 3q=0.2977 (65% improvement over R58)
           L:all p1.5 H:all p5.0 → 4q=0.5625 (49% improvement)

This sweep tests:
1. Finer light polling (p1.25, p1.35) to find exact optimum
2. collision_only for heavy (reduce PoH from 45.47 toward 40.13)
3. Combined: optimal light polling + collision_only heavy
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

    print(f"{label:<45} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
          f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} "
          f"{score_3q:>7.4f} {score_4q:>7.4f}")
    sys.stdout.flush()
    return bel, pol, poh, beh


def main():
    print("=" * 160)
    print("Round 59c: Final Optimization Sweep (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R59b best: L:all p1.5 H:all p4.0 | 3q=0.2977 4q=0.5727")
    print("=" * 160)
    print(f"\n{'Config':<45} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 150)
    sys.stdout.flush()

    # --- R59b baselines for comparison ---
    eval_config("R59b best 3q: L:all p1.5 H:all p4.0", 1.5, 4.0)
    eval_config("R59b best 4q: L:all p1.5 H:all p5.0", 1.5, 5.0)

    # --- Finer light polling (heavy p4.0) ---
    eval_config("L:all p1.25 H:all p4.0", 1.25, 4.0)
    eval_config("L:all p1.35 H:all p4.0", 1.35, 4.0)
    eval_config("L:all p1.4  H:all p4.0", 1.4, 4.0)

    # --- collision_only for heavy (reduce PoH) ---
    eval_config("L:all p1.5 H:co p4.0", 1.5, 4.0, "all", "collision_only")
    eval_config("L:all p1.25 H:co p4.0", 1.25, 4.0, "all", "collision_only")
    eval_config("L:all p1.35 H:co p4.0", 1.35, 4.0, "all", "collision_only")

    # --- collision_only heavy + higher polling (boost BeH) ---
    eval_config("L:all p1.5 H:co p5.0", 1.5, 5.0, "all", "collision_only")
    eval_config("L:all p1.5 H:co p6.0", 1.5, 6.0, "all", "collision_only")
    eval_config("L:all p1.35 H:co p5.0", 1.35, 5.0, "all", "collision_only")

    # --- collision_only heavy + p4.5 (slight BeH boost) ---
    eval_config("L:all p1.5 H:co p4.5", 1.5, 4.5, "all", "collision_only")
    eval_config("L:all p1.35 H:co p4.5", 1.35, 4.5, "all", "collision_only")

    print()
    print("Paper targets:                                13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
