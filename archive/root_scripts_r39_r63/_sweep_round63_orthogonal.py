"""Round 63: GB Orthogonal Assignment Test.

R62 diagnostic found: BeH GB_Rate=26% (low), PoH GB_Rate=38% (high, reversed).
Root cause: NOMA round-robin assigns multiple flows per RB, causing load-dependent
interference. Beta's bursty arrivals → more concurrent GB flows/RB → lower SINR.

R63 hypothesis: paper uses orthogonal GB assignment (unique slot×RB per flow),
making GB success rate load-independent. This would naturally decouple BeH/PoH:
- Beta (more candidates) → more GB successes → higher BeH
- Poisson (fewer candidates) → fewer GB successes → lower PoH

Test matrix:
1. R59 baseline (noma_round_robin, partial_sic f0.85/0.80)
2. orthogonal + R59 polling (1.25/4.0) - limited capacity
3. orthogonal + high polling (4.0/8.0) - full capacity
4. orthogonal + very high polling (8.0/16.0) - max capacity
5. orthogonal + full_sic (should be ~same as orthogonal alone)

All use R59 base config: Light(ds9 af0.85 all p1.25) Heavy(af0 af0.80 co p4.0)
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
                    gb_assignment_mode="noma_round_robin",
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
    sim.params.gb_assignment_mode = gb_assignment_mode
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
                gb_assignment_mode="noma_round_robin",
                gb_sic_mode="partial_sic",
                light_sic=0.85, heavy_sic=0.80,
                light_polling=1.25, heavy_polling=4.0,
                # R59 base config (fixed)
                light_mode="decode_strongest", light_margin=9.0,
                heavy_mode="all_fail", heavy_margin=0.0,
                light_filter="all", heavy_filter="collision_only"):
    bel_m = run_fig67_agent("beta", "light", light_sic, light_margin, light_mode,
                            light_filter, light_polling, gb_sic_mode, gb_assignment_mode)
    pol_m = run_fig67_agent("poisson", "light", light_sic, light_margin, light_mode,
                            light_filter, light_polling, gb_sic_mode, gb_assignment_mode)
    beh_m = run_fig67_agent("beta", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            heavy_filter, heavy_polling, gb_sic_mode, gb_assignment_mode)
    poh_m = run_fig67_agent("poisson", "heavy", heavy_sic, heavy_margin, heavy_mode,
                            heavy_filter, heavy_polling, gb_sic_mode, gb_assignment_mode)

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
    print("=" * 180)
    print("Round 63: GB Orthogonal Assignment Test (500sf x 3runs, -132 dBm)")
    print("Paper: BeL=13.71 PoL=8.68 PoH_67=40.13 BeH_67=~100(qualitative)")
    print("R59 baseline: BeL=14.58 PoL=8.89 PoH=42.60 BeH=74.50 | 3q=0.2817 4q=0.5417")
    print("Hypothesis: orthogonal GB decouples BeH/PoH (load-independent success rate)")
    print("=" * 180)
    print(f"\n{'Config':<55} {'BeL':>7} {'PoL':>7} {'PoH_67':>7} {'BeH_67':>7} "
          f"{'BeL_e':>7} {'PoL_e':>7} {'PoH_e':>7} {'BeH_e':>7} {'3q':>7} {'4q':>7}")
    print("-" * 165)
    sys.stdout.flush()

    # === R59 baseline (NOMA round-robin) ===
    print("--- R59 Baseline (NOMA round-robin) ---")
    sys.stdout.flush()
    eval_config("R59 baseline (noma_rr, psic 0.85/0.80, p1.25/4.0)")

    # === Orthogonal with R59 polling (capacity-limited) ===
    print("\n--- Orthogonal + R59 polling (capacity-limited) ---")
    sys.stdout.flush()
    eval_config("Orth + R59 polling (psic 0.85/0.80, p1.25/4.0)",
                gb_assignment_mode="orthogonal")
    eval_config("Orth + full_sic + R59 polling (p1.25/4.0)",
                gb_assignment_mode="orthogonal", gb_sic_mode="full_sic",
                light_sic=1.0, heavy_sic=1.0)

    # === Orthogonal with higher polling (more capacity) ===
    print("\n--- Orthogonal + higher polling (more capacity) ---")
    sys.stdout.flush()
    eval_config("Orth + psic 0.85/0.80, p4.0/8.0",
                gb_assignment_mode="orthogonal",
                light_polling=4.0, heavy_polling=8.0)
    eval_config("Orth + full_sic, p4.0/8.0",
                gb_assignment_mode="orthogonal", gb_sic_mode="full_sic",
                light_sic=1.0, heavy_sic=1.0,
                light_polling=4.0, heavy_polling=8.0)
    eval_config("Orth + psic 0.85/0.80, p4.0/12.0",
                gb_assignment_mode="orthogonal",
                light_polling=4.0, heavy_polling=12.0)
    eval_config("Orth + psic 0.85/0.80, p4.0/16.0",
                gb_assignment_mode="orthogonal",
                light_polling=4.0, heavy_polling=16.0)

    # === Orthogonal with light polling tuning ===
    print("\n--- Orthogonal + light polling tuning ---")
    sys.stdout.flush()
    eval_config("Orth + psic 0.85/0.80, p2.0/8.0",
                gb_assignment_mode="orthogonal",
                light_polling=2.0, heavy_polling=8.0)
    eval_config("Orth + psic 0.85/0.80, p1.25/8.0",
                gb_assignment_mode="orthogonal",
                light_polling=1.25, heavy_polling=8.0)
    eval_config("Orth + psic 0.85/0.80, p1.0/8.0",
                gb_assignment_mode="orthogonal",
                light_polling=1.0, heavy_polling=8.0)

    # === Orthogonal with no_sic (worst case, should match orthogonal alone) ===
    print("\n--- Orthogonal + no_sic (verify no NOMA interference) ---")
    sys.stdout.flush()
    eval_config("Orth + no_sic, p4.0/8.0",
                gb_assignment_mode="orthogonal", gb_sic_mode="no_sic",
                light_polling=4.0, heavy_polling=8.0)

    # === Best candidates with collision_only filter for light too ===
    print("\n--- Orthogonal + collision_only light (reduce BeL overshoot) ---")
    sys.stdout.flush()
    eval_config("Orth + co both + psic 0.85/0.80, p1.25/8.0",
                gb_assignment_mode="orthogonal",
                light_filter="collision_only",
                light_polling=1.25, heavy_polling=8.0)

    print()
    print("Paper targets:                                               13.71    8.68   40.13  ~100")
    print("3q = NormL1 excluding BeH (qualitative), 4q = including BeH")


if __name__ == "__main__":
    main()
