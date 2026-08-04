"""Round 60: 4-way distribution-adaptive configuration sweep.

Key insight: BeH undershoots (-26.5%) while PoH overshoots (+7.9%).
Both are heavy scenarios but different distributions. By using different
filters and polling for heavy_beta vs heavy_poisson, we can decouple them:
  - Heavy beta (BeH needs MORE GB): "all" filter + high polling
  - Heavy poisson (PoH needs LESS GB): "collision_only" filter + lower polling

Similarly for light:
  - Light beta (BeL overshoots +19.6%): "collision_only" filter (fewer GB candidates)
  - Light poisson (PoL perfect +1.2%): "all" filter (keep current)

R59 best baseline (1000sf x 5runs):
  L:all p1.25 H:co p4.0 → BeL=16.40 PoL=8.78 PoH=43.31 BeH=73.50 | 3q=0.2873 4q=0.5523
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


def eval_config(label,
                # Light beta (BeL)
                lb_filter, lb_polling,
                # Light poisson (PoL)
                lp_filter, lp_polling,
                # Heavy beta (BeH)
                hb_filter, hb_polling,
                # Heavy poisson (PoH)
                hp_filter, hp_polling,
                # Common physical layer params
                light_mode="decode_strongest", light_margin=9.0, light_sic=0.85,
                heavy_mode="all_fail", heavy_margin=0.0, heavy_sic=0.80):
    bel_m = run_fig67_agent("beta", "light", light_sic, light_margin, light_mode,
                            lb_filter, lb_polling)
    pol_m = run_fig67_agent("poisson", "light", light_sic, light_margin, light_mode,
                            lp_filter, lp_polling)
    beh_m = run_fig67_agent("beta", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            hb_filter, hb_polling)
    poh_m = run_fig67_agent("poisson", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            hp_filter, hp_polling)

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

    print(f"{label:<55} {bel:>7.2f} {pol:>7.2f} {poh:>7.2f} {beh:>7.2f} "
          f"{bel_e:>+7.3f} {pol_e:>+7.3f} {poh_e:>+7.3f} {beh_e:>+7.3f} "
          f"{score_3q:>7.4f} {score_4q:>7.4f}")
    sys.stdout.flush()
    return bel, pol, poh, beh


def main():
    print("=" * 170)
    print("Round 60: 4-Way Distribution-Adaptive Sweep (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R59 best (1000sf x 5runs): L:all p1.25 H:co p4.0 | 3q=0.2873 4q=0.5523")
    print("Strategy: decouple BeH/PoH via different filters for heavy_beta vs heavy_poisson")
    print("=" * 170)
    print(f"\n{'Config':<55} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 165)
    sys.stdout.flush()

    # --- R59 baseline (for comparison) ---
    eval_config("R59 baseline: L:all p1.25 H:co p4.0",
                "all", 1.25, "all", 1.25,
                "collision_only", 4.0, "collision_only", 4.0)

    # === Group 1: Distribution-adaptive HEAVY only (light fixed at R59) ===
    print("\n--- Group 1: Distribution-adaptive HEAVY (light = R59 baseline) ---")
    sys.stdout.flush()

    # H_beta:all (boost BeH) + H_poisson:co (reduce PoH)
    eval_config("H_beta:all p5.0 H_poisson:co p3.0",
                "all", 1.25, "all", 1.25,
                "all", 5.0, "collision_only", 3.0)
    eval_config("H_beta:all p6.0 H_poisson:co p3.0",
                "all", 1.25, "all", 1.25,
                "all", 6.0, "collision_only", 3.0)
    eval_config("H_beta:all p5.0 H_poisson:co p4.0",
                "all", 1.25, "all", 1.25,
                "all", 5.0, "collision_only", 4.0)
    eval_config("H_beta:all p6.0 H_poisson:co p4.0",
                "all", 1.25, "all", 1.25,
                "all", 6.0, "collision_only", 4.0)

    # === Group 2: Distribution-adaptive LIGHT only (heavy fixed at R59) ===
    print("\n--- Group 2: Distribution-adaptive LIGHT (heavy = R59 baseline) ---")
    sys.stdout.flush()

    # L_beta:co (reduce BeL) + L_poisson:all (keep PoL)
    eval_config("L_beta:co p1.25 L_poisson:all p1.25",
                "collision_only", 1.25, "all", 1.25,
                "collision_only", 4.0, "collision_only", 4.0)
    eval_config("L_beta:co p1.5 L_poisson:all p1.25",
                "collision_only", 1.5, "all", 1.25,
                "collision_only", 4.0, "collision_only", 4.0)
    eval_config("L_beta:co p2.0 L_poisson:all p1.25",
                "collision_only", 2.0, "all", 1.25,
                "collision_only", 4.0, "collision_only", 4.0)

    # === Group 3: Full 4-way distribution-adaptive ===
    print("\n--- Group 3: Full 4-way distribution-adaptive ---")
    sys.stdout.flush()

    eval_config("Full: Lb:co p1.25 Lp:all p1.25 Hb:all p5.0 Hp:co p3.0",
                "collision_only", 1.25, "all", 1.25,
                "all", 5.0, "collision_only", 3.0)
    eval_config("Full: Lb:co p1.5 Lp:all p1.25 Hb:all p5.0 Hp:co p3.0",
                "collision_only", 1.5, "all", 1.25,
                "all", 5.0, "collision_only", 3.0)
    eval_config("Full: Lb:co p1.5 Lp:all p1.25 Hb:all p6.0 Hp:co p3.0",
                "collision_only", 1.5, "all", 1.25,
                "all", 6.0, "collision_only", 3.0)
    eval_config("Full: Lb:co p2.0 Lp:all p1.25 Hb:all p6.0 Hp:co p3.0",
                "collision_only", 2.0, "all", 1.25,
                "all", 6.0, "collision_only", 3.0)

    # === Group 4: Tuned variants around best ===
    print("\n--- Group 4: Tuned variants ---")
    sys.stdout.flush()

    eval_config("Full: Lb:co p1.5 Lp:all p1.5 Hb:all p6.0 Hp:co p3.5",
                "collision_only", 1.5, "all", 1.5,
                "all", 6.0, "collision_only", 3.5)
    eval_config("Full: Lb:co p1.5 Lp:all p1.25 Hb:all p6.0 Hp:co p2.5",
                "collision_only", 1.5, "all", 1.25,
                "all", 6.0, "collision_only", 2.5)
    eval_config("Full: Lb:co p1.25 Lp:all p1.25 Hb:all p6.0 Hp:co p2.5",
                "collision_only", 1.25, "all", 1.25,
                "all", 6.0, "collision_only", 2.5)

    print()
    print("Paper targets:                                          13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
