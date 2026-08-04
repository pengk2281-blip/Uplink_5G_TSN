"""Round 59: gb_failure_filter + per-scenario polling sweep.

R58 baseline (1000sf x 5runs):
  BeL=15.87 (target 13.71, err +15.7%)
  PoL=?     (target 8.68)
  PoH=46.44 (target 40.13, err +16%)
  BeH=72.31 (target ~100, err -27%)
  3q NormL1=0.717, 4q=0.994

Key insight: gb_failure_filter="collision_only" excludes SINR-failures from GB
candidates. In light scenarios, most failures are SINR-based (few collisions),
so this dramatically reduces GB candidates → reduces overshoot.
In heavy scenarios, most failures are collision-based, so minimal impact.

Also tests per-scenario polling (lower polling for light = less GB capacity).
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


def eval_config(label, light_filter, light_polling,
                heavy_filter, heavy_polling,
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
    score_3q = abs(bel_e) + abs(pol_e) + abs(poh_e)  # BeH excluded (qualitative)

    print(f"{label:<50} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
          f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} "
          f"{score_3q:>7.4f} {score_4q:>7.4f}")
    sys.stdout.flush()
    return bel, pol, poh, beh


def main():
    print("=" * 160)
    print("Round 59: gb_failure_filter + Per-Scenario Polling Sweep (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R58 baseline: BeL=15.87 PoL=? PoH=46.44 BeH=72.31 | 3q=0.717 4q=0.994")
    print("=" * 160)
    print(f"\n{'Config':<50} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 155)
    sys.stdout.flush()

    # Config 0: R58 baseline (all filter, polling=4.0)
    eval_config("R58 baseline (all p4.0)",
                "all", 4.0, "all", 4.0)

    # Config 1: collision_only for both scenarios
    eval_config("collision_only both (p4.0)",
                "collision_only", 4.0, "collision_only", 4.0)

    # Config 2: Scenario-adaptive filter (collision_only light, all heavy)
    eval_config("L:collision_only H:all (p4.0)",
                "collision_only", 4.0, "all", 4.0)

    # Config 3: Lower polling for light (all filter)
    eval_config("L:all p2.0 H:all p4.0",
                "all", 2.0, "all", 4.0)

    # Config 4: Lower polling for light + collision_only
    eval_config("L:collision_only p2.0 H:all p4.0",
                "collision_only", 2.0, "all", 4.0)

    # Config 5: Higher polling for heavy (all filter)
    eval_config("L:all p4.0 H:all p6.0",
                "all", 4.0, "all", 6.0)

    # Config 6: Combined - collision_only light + higher polling heavy
    eval_config("L:collision_only p4.0 H:all p6.0",
                "collision_only", 4.0, "all", 6.0)

    # Config 7: collision_only light + lower polling light + all heavy
    eval_config("L:collision_only p2.0 H:all p4.0 [v2]",
                "collision_only", 2.0, "all", 4.0)

    # Config 8: polling=3.0 for light (middle ground)
    eval_config("L:all p3.0 H:all p4.0",
                "all", 3.0, "all", 4.0)

    # Config 9: collision_only + polling=3.0 for light
    eval_config("L:collision_only p3.0 H:all p4.0",
                "collision_only", 3.0, "all", 4.0)

    # Config 10: Higher polling for heavy + collision_only for light
    eval_config("L:collision_only p3.0 H:all p6.0",
                "collision_only", 3.0, "all", 6.0)

    # Config 11: collision_only both + higher polling heavy
    eval_config("L:collision_only p4.0 H:collision_only p6.0",
                "collision_only", 4.0, "collision_only", 6.0)

    print()
    print("Paper targets:                                     13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
