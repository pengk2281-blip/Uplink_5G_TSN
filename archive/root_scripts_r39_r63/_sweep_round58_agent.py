"""Round 58: Agent-track scenario-adaptive SIC factor sweep.

KEY INSIGHT: Round 57d static sweep showed gf_collision_mode is irrelevant
in heavy scenarios (all collision CTUs fail regardless). The agent track is
essential. This sweep tests DIFFERENT SIC factors per scenario at eval time
WITHOUT retraining, using existing cmappo_{scenario}_{distribution}.pt models.

Structural contradiction:
- Light overshoots (BeL=22.42 vs 13.71, PoL=16.42 vs 8.68) -> need LOWER SIC
- Heavy Beta undershoots (BeH=65.23 vs ~100) -> need HIGHER SIC
- Scenario-adaptive: lower SIC for light, higher SIC for heavy

Agent policy is fixed (trained on f=0.85); changing f at eval time changes
GB success rate without changing agent's resource allocation.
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
    """Run Fig.6/7 with agent track and custom SIC factor."""
    np.random.seed(seed)
    sim = make_sim_from_profile(
        scenario_devices(scenario), num_subframes, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    # Override SIC and collision parameters
    sim.params.gb_sic_mode = "partial_sic"
    sim.params.gb_sic_cancellation_factor = sic_factor
    sim.params.gf_collision_mode = gf_mode
    sim.params.gf_collision_sinr_margin_db = margin
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    from cmappo_v3 import CMAPPOAgent, PPOConfig
    model_path = Path("models") / f"cmappo_{scenario}_{distribution}.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison_with_agent(
            agent, num_runs=eval_runs, success_metric="deadline_satisfied",
        )
    return improvement_metrics(results, "default", 5)


def main():
    # Format: (light_sic, heavy_sic, margin, label)
    configs = [
        # Baseline: current default (f=0.85 both)
        (0.85, 0.85, 7.0, "L:s0.85 H:s0.85 m7 [baseline R54]"),
        # Scenario-adaptive: lower SIC for light, higher for heavy
        (0.80, 0.90, 7.0, "L:s0.80 H:s0.90 m7"),
        (0.80, 0.95, 7.0, "L:s0.80 H:s0.95 m7"),
        (0.80, 1.00, 7.0, "L:s0.80 H:s1.00 m7"),
        (0.75, 0.90, 7.0, "L:s0.75 H:s0.90 m7"),
        (0.75, 0.95, 7.0, "L:s0.75 H:s0.95 m7"),
        (0.75, 1.00, 7.0, "L:s0.75 H:s1.00 m7"),
        (0.70, 0.95, 7.0, "L:s0.70 H:s0.95 m7"),
        (0.70, 1.00, 7.0, "L:s0.70 H:s1.00 m7"),
        # With higher margin (more GB candidates in heavy)
        (0.75, 0.95, 9.0, "L:s0.75 H:s0.95 m9"),
        (0.75, 1.00, 9.0, "L:s0.75 H:s1.00 m9"),
        (0.70, 1.00, 9.0, "L:s0.70 H:s1.00 m9"),
        # With all_fail for heavy (max GB candidates)
        (0.75, 0.95, 0.0, "L:s0.75 H:s0.95 af"),
        (0.70, 1.00, 0.0, "L:s0.70 H:s1.00 af"),
    ]

    print("=" * 130)
    print("Round 58: Agent-track Scenario-Adaptive SIC Sweep (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R54 baseline: BeL=22.42 PoL=16.42 PoH=48.80 BeH=65.23")
    print("=" * 130)
    print(f"\n{'Config':<40} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'score':>7}")
    print("-" * 120)
    sys.stdout.flush()

    for lsic, hsic, margin, label in configs:
        gf_mode = "all_fail" if margin == 0.0 else "decode_strongest"

        bel_m = run_fig67_agent("beta", "light", lsic, margin, gf_mode)
        pol_m = run_fig67_agent("poisson", "light", lsic, margin, gf_mode)
        beh_m = run_fig67_agent("beta", "heavy", hsic, margin, gf_mode)
        poh_m = run_fig67_agent("poisson", "heavy", hsic, margin, gf_mode)

        bel = float(bel_m[str(PAPER_TARGETS[("beta","light")]["metric"])])
        pol = float(pol_m[str(PAPER_TARGETS[("poisson","light")]["metric"])])
        beh = float(beh_m[str(PAPER_TARGETS[("beta","heavy")]["metric"])])
        poh = float(poh_m[str(PAPER_TARGETS[("poisson","heavy")]["metric"])])

        # Score: relative error to targets (lower is better)
        bel_e = (bel - 13.71) / 13.71
        pol_e = (pol - 8.68) / 8.68
        poh_e = (poh - 40.13) / 40.13
        beh_e = (beh - 100.0) / 100.0  # BeH target ~100%
        score = abs(bel_e) + abs(pol_e) + abs(poh_e) + abs(beh_e)

        print(f"{label:<40} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
              f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} {score:>7.4f}")
        sys.stdout.flush()

    print()
    print("Paper targets:                          13.71    8.68   40.13  ~100")
    print("R54 baseline:                           22.42   16.42   48.80  65.23")


if __name__ == "__main__":
    main()
