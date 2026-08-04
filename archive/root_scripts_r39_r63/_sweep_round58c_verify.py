"""Round 58c: Production-scale verification of top configs from R58b.

Top configs to verify at 1000sf x 5 runs:
1. L:ds9 H:af s0.85       (best 4q score=0.88, BeH=74.25)
2. L:ds9 H:ds13 s1.00     (best 3q score=0.47, PoH=37.40 near target)
3. L:ds9 H_beta:af s0.85 + H_poisson:ds13 s1.00  (distribution-adaptive, projected 4q=0.73)
4. L:ds9 H:af s0.80       (lower PoH overshoot, BeH=72.50)

Also includes R54 baseline (m7 s0.85) for comparison.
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
                    gf_mode="decode_strongest", num_subframes=1000, eval_runs=5, seed=42):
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


def eval_config(label, light_mode, light_margin, light_sic,
                heavy_beta_mode, heavy_beta_margin, heavy_beta_sic,
                heavy_poisson_mode, heavy_poisson_margin, heavy_poisson_sic):
    """Evaluate a single configuration with potentially different heavy beta/poisson params."""
    bel_m = run_fig67_agent("beta", "light", light_sic, light_margin, light_mode)
    pol_m = run_fig67_agent("poisson", "light", light_sic, light_margin, light_mode)
    beh_m = run_fig67_agent("beta", "heavy", heavy_beta_sic, heavy_beta_margin, heavy_beta_mode)
    poh_m = run_fig67_agent("poisson", "heavy", heavy_poisson_sic, heavy_poisson_margin, heavy_poisson_mode)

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

    print(f"{label:<45} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
          f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} "
          f"{score_3q:>7.4f} {score_4q:>7.4f}")
    sys.stdout.flush()
    return bel, pol, poh, beh


def main():
    print("=" * 150)
    print("Round 58c: Production-Scale Verification (1000sf x 5runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R54 baseline (1000sf x 10): BeL=22.42 PoL=16.42 PoH=48.80 BeH=65.23")
    print("=" * 150)
    print(f"\n{'Config':<45} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 145)
    sys.stdout.flush()

    # R54 baseline
    eval_config("R54 baseline (ds7 s0.85 both)",
                "decode_strongest", 7, 0.85,
                "decode_strongest", 7, 0.85,
                "decode_strongest", 7, 0.85)

    # Config 1: L:ds9 H:af s0.85 (best 4q from R58b)
    eval_config("L:ds9 H:af s0.85",
                "decode_strongest", 9, 0.85,
                "all_fail", 0, 0.85,
                "all_fail", 0, 0.85)

    # Config 2: L:ds9 H:af s0.80 (lower PoH overshoot)
    eval_config("L:ds9 H:af s0.80",
                "decode_strongest", 9, 0.85,
                "all_fail", 0, 0.80,
                "all_fail", 0, 0.80)

    # Config 3: L:ds9 H:ds13 s1.00 (best 3q from R58b)
    eval_config("L:ds9 H:ds13 s1.00",
                "decode_strongest", 9, 0.85,
                "decode_strongest", 13, 1.00,
                "decode_strongest", 13, 1.00)

    # Config 4: Distribution-adaptive (af for beta heavy, ds13 for poisson heavy)
    eval_config("L:ds9 H_beta:af0.85 H_poisson:ds13s1.00",
                "decode_strongest", 9, 0.85,
                "all_fail", 0, 0.85,
                "decode_strongest", 13, 1.00)

    # Config 5: Distribution-adaptive with lower af SIC
    eval_config("L:ds9 H_beta:af0.80 H_poisson:ds13s1.00",
                "decode_strongest", 9, 0.85,
                "all_fail", 0, 0.80,
                "decode_strongest", 13, 1.00)

    print()
    print("Paper targets:                            13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
