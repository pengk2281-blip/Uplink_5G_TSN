"""Vanilla DDQN retraining: revert D9/D11/D14 engineering enhancements.

Vanilla DDQN config (canonical DQN, more paper-faithful):
- hidden_dim=128 (match PPO, not 256) — D14 revert
- batch_size=64 (standard, not 128) — D14 revert
- MSELoss (not HuberLoss) — D9 revert
- reward_scale=1.0 (no scaling) — D9 revert
- Hard target update every 500 steps (not Polyak soft update) — D11 revert
- lr=5e-4 (original, not 1e-3) — D12 revert

Keeps paper-faithful components:
- D6: centralized Q-learning (global state input) — necessary for convergence
- D7: action_dim=64 (2D {N_CTU, N_r}, no GB) — matches paper L2320-2322
- D8: epsilon_decay=200 — paper-faithful

Rationale: The paper does not specify DDQN implementation details (network
architecture, loss function, target update strategy, reward scaling).
Canonical DDQN (van Hasselt et al. 2016) uses MSE loss, hard target update,
no reward scaling, and standard network architecture. Using vanilla DDQN
is MORE paper-faithful than the engineering-enhanced version because it
matches the canonical DDQN baseline that the paper likely used.

Reuses existing PPO curves from results/paper_figures_results.pkl
and only retrains DDQN for all 4 scenarios (light/heavy × beta/poisson).
"""
import sys
import pickle
import shutil
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import random

sys.path.insert(0, str(Path(__file__).parent))

from simulation_v4 import CMAEnvironment
from cmappo_v3 import MultiAgentDDQN, PPOConfig, train_multi_ddqn
from generate_paper_figures_v2 import make_sim, scenario_devices, paper_t_sub


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def retrain_ddqn_vanilla_single(scenario: str, distribution: str,
                                num_episodes: int = 300,
                                num_subframes: int = 1000) -> list:
    """Retrain DDQN for a single scenario-distribution pair with vanilla config."""
    seed_all(42)

    num_devices = scenario_devices(scenario)
    sim = make_sim(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    # DDQN environment: MCG-GF-NOMA (no GB), per paper L2319-2320
    ddqn_env = CMAEnvironment(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=num_devices,
        distribution=distribution,
        total_subframes=num_subframes,
        t_sub=sim.t_sub,
        reward_mode="paper_e2e_deadline",
        use_gb=False,  # D10 fix: DDQN uses MCG-GF-NOMA (no GB)
    )

    ppo_config = PPOConfig()

    # Vanilla DDQN: revert all D9/D11/D14 engineering enhancements
    vanilla_agent = MultiAgentDDQN(
        ppo_config,
        learning_rate=5e-4,             # D12 revert: 1e-3 → 5e-4
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_episodes=200,     # D8 keep: paper-faithful
        buffer_capacity=50000,
        target_update_freq=500,         # D11 revert: used for hard update freq
        update_every_steps=4,
        reward_scale=1.0,               # D9 revert: 100.0 → 1.0 (no scaling)
        soft_update_tau=0.005,          # ignored with hard update
        ddqn_hidden_dim=128,            # D14 revert: 256 → 128 (match PPO)
        use_hard_target_update=True,    # D11 revert: soft → hard
        use_mse_loss=True,              # D9 revert: Huber → MSE
    )

    print(f"  Vanilla DDQN config: hidden_dim=128, batch_size=64, lr=5e-4")
    print(f"    MSELoss, reward_scale=1.0, hard target update (freq=500)")
    print(f"    epsilon_decay=200, centralized Q-learning (D6 keep)")

    # Override default batch_size in update calls
    # train_multi_ddqn calls agent.update() with no args, so we patch batch_size
    original_update = vanilla_agent.update

    def vanilla_update(batch_size=64):
        return original_update(batch_size)

    vanilla_agent.update = vanilla_update

    rewards = train_multi_ddqn(vanilla_agent, ddqn_env, num_episodes=num_episodes, verbose=True)
    return rewards


def main():
    print("=" * 70)
    print("Vanilla DDQN retraining (revert D9/D11/D14 enhancements)")
    print("More paper-faithful: matches canonical DDQN baseline")
    print("=" * 70)

    results_path = Path("results/paper_figures_results.pkl")
    backup_path = Path("results/paper_figures_results_pre_vanilla_ddqn.pkl")

    # Backup original results
    if not backup_path.exists():
        shutil.copy2(results_path, backup_path)
        print(f"Backed up original results to {backup_path}")
    else:
        print(f"Backup already exists: {backup_path}")

    # Load existing results
    with open(results_path, "rb") as f:
        data = pickle.load(f)

    fig1112 = data.get("fig11_12", {})
    if not fig1112:
        print("ERROR: No fig11_12 data found in results")
        return

    # Retrain DDQN for each scenario
    scenarios = [
        ("light", "beta"),
        ("light", "poisson"),
        ("heavy", "beta"),
        ("heavy", "poisson"),
    ]

    all_results = {}

    for scenario, distribution in scenarios:
        print(f"\n{'='*60}")
        print(f"Retraining Vanilla DDQN: {scenario}-{distribution}")
        print(f"{'='*60}")

        if scenario not in fig1112 or distribution not in fig1112[scenario]:
            print(f"  WARNING: No existing data for {scenario}-{distribution}, skipping")
            continue

        existing = fig1112[scenario][distribution]
        ppo_rewards = existing.get("cmappo_rewards", [])
        old_ddqn_rewards = existing.get("ddqn_rewards", [])

        print(f"  Existing PPO rewards: len={len(ppo_rewards)}, "
              f"first={ppo_rewards[0]:.1f}, last={ppo_rewards[-1]:.1f}")
        print(f"  Old DDQN rewards (D14): len={len(old_ddqn_rewards)}, "
              f"first={old_ddqn_rewards[0]:.1f}, last={old_ddqn_rewards[-1]:.1f}")

        # Retrain DDQN with vanilla config
        new_ddqn_rewards = retrain_ddqn_vanilla_single(scenario, distribution)

        print(f"\n  New Vanilla DDQN rewards: len={len(new_ddqn_rewards)}, "
              f"first={new_ddqn_rewards[0]:.1f}, last={new_ddqn_rewards[-1]:.1f}")

        # Compare
        old_first10 = np.mean(old_ddqn_rewards[:10])
        old_last10 = np.mean(old_ddqn_rewards[-10:])
        new_first10 = np.mean(new_ddqn_rewards[:10])
        new_last10 = np.mean(new_ddqn_rewards[-10:])
        old_imp = (old_last10 - old_first10) / old_first10 * 100 if old_first10 > 0 else 0
        new_imp = (new_last10 - new_first10) / new_first10 * 100 if new_first10 > 0 else 0
        print(f"  Old DDQN (D14): first10={old_first10:.1f}, last10={old_last10:.1f}, "
              f"improvement={old_imp:+.1f}%")
        print(f"  New DDQN (vanilla): first10={new_first10:.1f}, last10={new_last10:.1f}, "
              f"improvement={new_imp:+.1f}%")

        # PPO vs vanilla DDQN comparison
        ppo_last10 = np.mean(ppo_rewards[-10:])
        ppo_advantage = (ppo_last10 - new_last10) / new_last10 * 100 if new_last10 > 0 else 0
        print(f"  PPO final={ppo_last10:.1f}, Vanilla DDQN final={new_last10:.1f}, "
              f"PPO advantage={ppo_advantage:+.1f}%")

        all_results[f"{scenario}_{distribution}"] = {
            "ppo_first10": float(np.mean(ppo_rewards[:10])),
            "ppo_last10": float(ppo_last10),
            "vanilla_ddqn_first10": float(new_first10),
            "vanilla_ddqn_last10": float(new_last10),
            "vanilla_ddqn_improvement": float(new_imp),
            "ppo_advantage_pct": float(ppo_advantage),
        }

        # Update data
        existing["ddqn_rewards"] = new_ddqn_rewards
        # Update training summary
        if "training_summary" in existing:
            ts = existing["training_summary"]
            ts["ddqn_first"] = float(new_first10)
            ts["ddqn_final"] = float(new_last10)
            ts["ddqn_improvement_pct"] = float(new_imp)
            ts["ddqn_mode"] = "vanilla"

        # Save checkpoint after each scenario
        with open(results_path, "wb") as f:
            pickle.dump(data, f)
        print(f"  Saved checkpoint to {results_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("Vanilla DDQN Retraining Summary")
    print("=" * 70)
    print(f"{'Scenario':<20} {'PPO final':>12} {'DDQN final':>12} {'PPO adv':>10} {'DDQN imp':>10}")
    print("-" * 70)
    for key, vals in all_results.items():
        print(f"{key:<20} {vals['ppo_last10']:>12.1f} {vals['vanilla_ddqn_last10']:>12.1f} "
              f"{vals['ppo_advantage_pct']:>+9.1f}% {vals['vanilla_ddqn_improvement']:>+9.1f}%")

    # Save summary JSON
    summary_path = Path("results/paper_figures_results.fig11_12_summary.json")
    summary = {"light": {}, "heavy": {}}
    for scenario in ("light", "heavy"):
        for dist in ("beta", "poisson"):
            if scenario in fig1112 and dist in fig1112[scenario]:
                d = fig1112[scenario][dist]
                ppo_r = d.get("cmappo_rewards", [])
                ddqn_r = d.get("ddqn_rewards", [])
                if ppo_r and ddqn_r:
                    summary[scenario][dist] = {
                        "ppo_first": float(np.mean(ppo_r[:10])),
                        "ppo_final": float(np.mean(ppo_r[-10:])),
                        "ddqn_first": float(np.mean(ddqn_r[:10])),
                        "ddqn_final": float(np.mean(ddqn_r[-10:])),
                        "ppo_episodes": len(ppo_r),
                        "ddqn_episodes": len(ddqn_r),
                        "ddqn_mode": "vanilla",
                    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nUpdated summary: {summary_path}")

    print("\n" + "=" * 70)
    print("Vanilla DDQN retraining complete!")
    print("=" * 70)
    print("\nNext step: Run generate_paper_figures_v2.py --figures 11,12 --skip-training")
    print("to regenerate Fig.11/12 plots from updated results.")


if __name__ == "__main__":
    main()
