"""Train CMA-PPO agents with profile-aligned configuration.

This script ensures training uses the same profile settings (gb_polling,
ctu_allocation_mode, path_loss_exponent, flow_type_probabilities) as the
evaluation path (make_sim_from_profile), eliminating train-eval config
mismatch that previously destabilised agent performance.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE, fig67_profile_metadata
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from simulation_v4 import FullSimulationV4


def train_one_model(
    distribution: str,
    scenario: str,
    num_episodes: int,
    total_subframes: int,
    profile: str,
    seed: int,
    early_stop_patience: int = 3,
    eval_window: int = 50,
) -> str:
    """Train and save a CMA-PPO agent for one (distribution, scenario) pair."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    # Build sim with the SAME profile as evaluation (fixes train-eval mismatch)
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        total_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        profile,
    )
    # Round 59: Apply scenario-adaptive parameters (same as eval)
    # Single unified config for paper fidelity. R60 distribution-adaptive
    # results retained as reference only (see project_memory).
    sim.params.gb_sic_mode = "partial_sic"
    if scenario == "light":
        sim.params.gf_collision_mode = "decode_strongest"
        sim.params.gf_collision_sinr_margin_db = 9.0
        sim.params.gb_sic_cancellation_factor = 0.85
        sim.params.gb_failure_filter = "all"
        sim.params.gb_polling_ctus_per_reserved_slot = 1.25
    else:  # heavy
        sim.params.gf_collision_mode = "all_fail"
        sim.params.gf_collision_sinr_margin_db = 0.0
        sim.params.gb_sic_cancellation_factor = 0.80
        sim.params.gb_failure_filter = "collision_only"
        sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    # Use paper_dynamic_repetition to enable 3D action space {N_CTU, N_r, N_GB}
    # (P5-1 fix: offset_head removed, start_offset fixed to CG index i per Fig.3).
    # static_mcg_slots locks N_r to base config, degrading repetition_head to metadata.
    # paper_dynamic_repetition lets N_r control the MCG CTU window per paper L1170-1186.
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    print(f"\n{'='*60}")
    print(f"Training CMA-PPO: {distribution}/{scenario}, profile={profile}")
    print(f"  episodes={num_episodes}, subframes={total_subframes}")
    print(f"  early_stop_patience={early_stop_patience}, eval_window={eval_window}")
    print(f"  gb_polling={sim.params.gb_polling_ctus_per_reserved_slot}, "
          f"ctu_allocation={sim.params.ctu_allocation_mode}, "
          f"eta={sim.params.path_loss_exponent}")
    print(f"  action_projection_mode=paper_dynamic_repetition (3D action space)")
    print(f"{'='*60}")

    sim.run_cma_ppo_training(
        num_episodes=num_episodes,
        total_subframes=total_subframes,
        auto_evaluate=False,
        reward_mode="paper_e2e_deadline",
        action_projection_mode="paper_dynamic_repetition",
        early_stop_patience=early_stop_patience,
        eval_window=eval_window,
        skip_ddqn=True,
    )
    save_path = f"models/cmappo_{scenario}_{distribution}.pt"
    print(f"\nModel saved: {save_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CMA-PPO with profile alignment")
    parser.add_argument("--episodes", type=int, default=300,
                        help="Training episodes per model (default 300)")
    parser.add_argument("--subframes", type=int, default=1000,
                        help="Subframes per episode (default 1000)")
    parser.add_argument("--profile", default=DEFAULT_FIG67_ASSUMPTION_PROFILE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", nargs="+", default=["light", "heavy"])
    parser.add_argument("--distributions", nargs="+", default=["beta", "poisson"])
    parser.add_argument("--early-stop-patience", type=int, default=3,
                        help="Early stop after N windows without improvement (0=disabled, default 3)")
    parser.add_argument("--eval-window", type=int, default=50,
                        help="Early stop evaluation window in episodes (default 50)")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)

    for distribution in args.distributions:
        for scenario in args.scenarios:
            train_one_model(
                distribution=distribution,
                scenario=scenario,
                num_episodes=args.episodes,
                total_subframes=args.subframes,
                profile=args.profile,
                seed=args.seed,
                early_stop_patience=args.early_stop_patience,
                eval_window=args.eval_window,
            )

    print(f"\n{'='*60}")
    print("All models trained. Run evaluation:")
    print("  python generate_paper_figures_v2.py --mode all --figures 5-12")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
