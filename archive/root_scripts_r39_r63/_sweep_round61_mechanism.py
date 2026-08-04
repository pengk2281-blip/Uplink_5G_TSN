"""Round 61: Mechanism difference exploration.

Test 3 hypotheses for structural BeL overshoot (+19.6%) and BeH undershoot (-26.5%):

H1: GB success determination too strict (SINR-based SIC with residual interference)
    - Test: full_sic f=1.0 (perfect SIC, max GB success) vs partial_sic f=0.85
    - If BeH jumps significantly, GB SINR check is the bottleneck

H2: Path loss exponent affects SINR failure rate
    - Test: d^-3, d^-3.5, d^-4 (current)
    - Lower exponent → fewer SINR failures → fewer GB candidates → lower BeL overshoot

H3: GB capacity bottleneck (polling CTUs per reserved slot)
    - Test: polling=4.0 (current), 8.0, 12.0, 16.0
    - Higher polling → more GB flows served → higher BeH

All tests use R59 base config (single unified, no distribution-adaptive):
  Light: decode_strongest m=9, partial_sic f=0.85, filter="all", polling=1.25
  Heavy: all_fail m=0, partial_sic f=0.80, filter="collision_only", polling=4.0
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
                    polling=4.0, gb_sic_mode="partial_sic",
                    path_loss_exponent=4.0,
                    num_subframes=500, eval_runs=3, seed=42):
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
    sim.params.gb_sic_mode = gb_sic_mode
    sim.params.gb_sic_cancellation_factor = sic_factor
    sim.params.gf_collision_mode = gf_mode
    sim.params.gf_collision_sinr_margin_db = margin
    sim.params.gb_failure_filter = gb_failure_filter
    sim.params.gb_polling_ctus_per_reserved_slot = polling
    sim.params.path_loss_exponent = path_loss_exponent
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


def eval_config(label,
                # GB SIC parameters
                gb_sic_mode="partial_sic", light_sic=0.85, heavy_sic=0.80,
                # Path loss
                path_loss_exponent=4.0,
                # Polling (overrides R59 defaults if specified)
                light_polling=1.25, heavy_polling=4.0,
                # R59 base config (fixed)
                light_mode="decode_strongest", light_margin=9.0,
                heavy_mode="all_fail", heavy_margin=0.0,
                light_filter="all", heavy_filter="collision_only"):
    bel_m = run_fig67_agent("beta", "light", light_sic, light_margin, light_mode,
                            light_filter, light_polling, gb_sic_mode,
                            path_loss_exponent)
    pol_m = run_fig67_agent("poisson", "light", light_sic, light_margin, light_mode,
                            light_filter, light_polling, gb_sic_mode,
                            path_loss_exponent)
    beh_m = run_fig67_agent("beta", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            heavy_filter, heavy_polling, gb_sic_mode,
                            path_loss_exponent)
    poh_m = run_fig67_agent("poisson", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            heavy_filter, heavy_polling, gb_sic_mode,
                            path_loss_exponent)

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

    print(f"{label:<60} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
          f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} "
          f"{score_3q:>7.4f} {score_4q:>7.4f}")
    sys.stdout.flush()
    return bel, pol, poh, beh


def main():
    print("=" * 180)
    print("Round 61: Mechanism Difference Exploration (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R59 baseline: BeL=16.40 PoL=8.78 PoH=43.31 BeH=73.50 | 3q=0.2873 4q=0.5523")
    print("H1: GB success too strict (SINR-based) | H2: Path loss d^-4 too aggressive | H3: GB capacity bottleneck")
    print("=" * 180)
    print(f"\n{'Config':<60} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 170)
    sys.stdout.flush()

    # === R59 baseline ===
    print("--- R59 Baseline ---")
    sys.stdout.flush()
    eval_config("R59 baseline (partial_sic f0.85/0.80, d^-4, p1.25/4.0)")

    # === H1: GB SIC mode (success determination) ===
    print("\n--- H1: GB SIC Mode (success determination) ---")
    sys.stdout.flush()
    # full_sic = perfect SIC cancellation (max GB success rate)
    eval_config("H1a: full_sic f1.0 (perfect SIC, both)",
                gb_sic_mode="full_sic", light_sic=1.0, heavy_sic=1.0)
    # full_sic with R59 SIC factors (test if mode itself matters)
    eval_config("H1b: full_sic f0.85/0.80 (R59 factors)",
                gb_sic_mode="full_sic", light_sic=0.85, heavy_sic=0.80)
    # no_sic = no cancellation (min GB success rate, worst case)
    eval_config("H1c: no_sic (no cancellation, worst case)",
                gb_sic_mode="no_sic")
    # partial_sic with higher factor (approaching full_sic)
    eval_config("H1d: partial_sic f0.95 (near-perfect)",
                gb_sic_mode="partial_sic", light_sic=0.95, heavy_sic=0.95)
    eval_config("H1e: partial_sic f1.0 (= full_sic equivalent)",
                gb_sic_mode="partial_sic", light_sic=1.0, heavy_sic=1.0)

    # === H2: Path loss exponent ===
    print("\n--- H2: Path Loss Exponent ---")
    sys.stdout.flush()
    eval_config("H2a: d^-3.0 (less SINR failure)",
                path_loss_exponent=3.0)
    eval_config("H2b: d^-3.5 (moderate SINR failure)",
                path_loss_exponent=3.5)
    eval_config("H2c: d^-4.0 (current, more SINR failure)",
                path_loss_exponent=4.0)
    # Combined: d^-3 + full_sic (both mechanisms relaxed)
    eval_config("H2d: d^-3.0 + full_sic f1.0 (both relaxed)",
                path_loss_exponent=3.0, gb_sic_mode="full_sic",
                light_sic=1.0, heavy_sic=1.0)

    # === H3: GB polling capacity ===
    print("\n--- H3: GB Polling Capacity ---")
    sys.stdout.flush()
    eval_config("H3a: polling p1.25/4.0 (R59 baseline)",
                light_polling=1.25, heavy_polling=4.0)
    eval_config("H3b: polling p1.25/8.0 (double heavy)",
                light_polling=1.25, heavy_polling=8.0)
    eval_config("H3c: polling p1.25/12.0 (triple heavy)",
                light_polling=1.25, heavy_polling=12.0)
    eval_config("H3d: polling p1.25/16.0 (4x heavy)",
                light_polling=1.25, heavy_polling=16.0)
    # Combined: high polling + full_sic
    eval_config("H3e: polling p1.25/8.0 + full_sic f1.0",
                light_polling=1.25, heavy_polling=8.0,
                gb_sic_mode="full_sic", light_sic=1.0, heavy_sic=1.0)

    # === Combined best hypotheses ===
    print("\n--- Combined: Best Hypotheses ---")
    sys.stdout.flush()
    eval_config("Combo1: d^-3.5 + full_sic f1.0 + p1.25/8.0",
                path_loss_exponent=3.5, gb_sic_mode="full_sic",
                light_sic=1.0, heavy_sic=1.0,
                light_polling=1.25, heavy_polling=8.0)
    eval_config("Combo2: d^-3.0 + full_sic f1.0 + p1.25/6.0",
                path_loss_exponent=3.0, gb_sic_mode="full_sic",
                light_sic=1.0, heavy_sic=1.0,
                light_polling=1.25, heavy_polling=6.0)

    print()
    print("Paper targets:                                               13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
