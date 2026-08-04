"""Round 58b: Scenario-adaptive agent-track sweep.

R58 findings:
- SIC factor has NO effect on light scenarios (GB volume too low)
- m9 gives BeL=14.02 (near target 13.71)
- af (all_fail) mode gives BeH=85.25, PoH=53.73 (with f=1.00)
- Scenario-adaptive (m9 light + af heavy) projected score ~0.89

This sweep explicitly tests scenario-adaptive configs:
- Light: m9 (fixed, BeL near-perfect)
- Heavy: af with various SIC factors (0.80-1.00) to find PoH/BeH balance
- Also tests higher single margins (m10, m11) for comparison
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
                    gf_mode="decode_strongest", num_subframes=500, eval_runs=3, seed=42):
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


def main():
    # Format: (light_mode, light_m, light_sic, heavy_mode, heavy_m, heavy_sic, label)
    configs = [
        # --- Scenario-adaptive: m9 light + all_fail heavy with various SIC ---
        ("decode_strongest", 9, 0.85, "all_fail", 0, 0.80, "L:ds9 H:af s0.80"),
        ("decode_strongest", 9, 0.85, "all_fail", 0, 0.85, "L:ds9 H:af s0.85"),
        ("decode_strongest", 9, 0.85, "all_fail", 0, 0.90, "L:ds9 H:af s0.90"),
        ("decode_strongest", 9, 0.85, "all_fail", 0, 0.95, "L:ds9 H:af s0.95"),
        ("decode_strongest", 9, 0.85, "all_fail", 0, 1.00, "L:ds9 H:af s1.00"),
        # --- Single config: higher margins with f=1.00 ---
        ("decode_strongest", 10, 0.85, "decode_strongest", 10, 1.00, "ds10 s1.00 [single]"),
        ("decode_strongest", 11, 0.85, "decode_strongest", 11, 1.00, "ds11 s1.00 [single]"),
        ("decode_strongest", 13, 0.85, "decode_strongest", 13, 1.00, "ds13 s1.00 [single]"),
        # --- Scenario-adaptive: m9 light + ds heavy with high margin+sic ---
        ("decode_strongest", 9, 0.85, "decode_strongest", 11, 1.00, "L:ds9 H:ds11 s1.00"),
        ("decode_strongest", 9, 0.85, "decode_strongest", 13, 1.00, "L:ds9 H:ds13 s1.00"),
        # --- Scenario-adaptive: af light + af heavy (max GB everywhere) ---
        ("all_fail", 0, 0.85, "all_fail", 0, 0.85, "af both s0.85"),
        ("all_fail", 0, 0.85, "all_fail", 0, 1.00, "af both H:s1.00"),
    ]

    print("=" * 140)
    print("Round 58b: Scenario-Adaptive Agent-Track Sweep (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R54 baseline: BeL=22.42 PoL=16.42 PoH=48.80 BeH=65.23 | score=1.63(500sf)")
    print("=" * 140)
    print(f"\n{'Config':<30} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'score':>7}")
    print("-" * 120)
    sys.stdout.flush()

    for lm, lmar, lsic, hm, hmar, hsic, label in configs:
        bel_m = run_fig67_agent("beta", "light", lsic, lmar, lm)
        pol_m = run_fig67_agent("poisson", "light", lsic, lmar, lm)
        beh_m = run_fig67_agent("beta", "heavy", hsic, hmar, hm)
        poh_m = run_fig67_agent("poisson", "heavy", hsic, hmar, hm)

        bel = float(bel_m[str(PAPER_TARGETS[("beta","light")]["metric"])])
        pol = float(pol_m[str(PAPER_TARGETS[("poisson","light")]["metric"])])
        beh = float(beh_m[str(PAPER_TARGETS[("beta","heavy")]["metric"])])
        poh = float(poh_m[str(PAPER_TARGETS[("poisson","heavy")]["metric"])])

        bel_e = (bel - 13.71) / 13.71
        pol_e = (pol - 8.68) / 8.68
        poh_e = (poh - 40.13) / 40.13
        beh_e = (beh - 100.0) / 100.0
        score = abs(bel_e) + abs(pol_e) + abs(poh_e) + abs(beh_e)

        print(f"{label:<30} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
              f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} {score:>7.4f}")
        sys.stdout.flush()

    print()
    print("Paper targets:              13.71    8.68   40.13  ~100")


if __name__ == "__main__":
    main()
