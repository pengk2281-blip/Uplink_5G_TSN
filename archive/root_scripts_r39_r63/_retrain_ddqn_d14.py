"""D14 fix: Retrain only DDQN with hidden_dim=256, batch_size=128.

Reuses existing PPO curves from results/paper_figures_results.pkl
and only retrains DDQN for all 4 scenarios (light/heavy × beta/poisson).
Saves ~75% of training time vs full retraining.
"""
import sys
import pickle
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import random

sys.path.insert(0, str(Path(__file__).parent))

from simulation_v4 import CMAEnvironment, FullSimulationV4
from system_model_v3 import create_system
from cmappo_v3 import MultiAgentDDQN, PPOConfig, train_multi_ddqn
from generate_paper_figures_v2 import make_sim, scenario_devices, paper_t_sub


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def retrain_ddqn_single(scenario: str, distribution: str,
                        num_episodes: int = 300,
                        num_subframes: int = 1000) -> list:
    """Retrain DDQN for a single scenario-distribution pair with D14 fix."""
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
    # D14 fix: hidden_dim=256, batch_size=128 (passed via constructor)
    ddqn_agent = MultiAgentDDQN(ppo_config)

    print(f"  DDQN config: hidden_dim=256, batch_size=128, lr={1e-3}, "
          f"epsilon_decay={ddqn_agent.epsilon_decay_episodes}, "
          f"soft_tau={ddqn_agent.soft_update_tau}")

    rewards = train_multi_ddqn(ddqn_agent, ddqn_env, num_episodes=num_episodes, verbose=True)
    return rewards


def main():
    print("=" * 70)
    print("D14 fix: Retrain DDQN only (reuse existing PPO curves)")
    print("=" * 70)

    results_path = Path("results/paper_figures_results.pkl")
    backup_path = Path("results/paper_figures_results_pre_d14.pkl")

    # Backup original results
    if not backup_path.exists():
        shutil.copy2(results_path, backup_path)
        print(f"Backed up original results to {backup_path}")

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

    for scenario, distribution in scenarios:
        print(f"\n{'='*60}")
        print(f"Retraining DDQN: {scenario}-{distribution}")
        print(f"{'='*60}")

        if scenario not in fig1112 or distribution not in fig1112[scenario]:
            print(f"  WARNING: No existing data for {scenario}-{distribution}, skipping")
            continue

        existing = fig1112[scenario][distribution]
        ppo_rewards = existing.get("cmappo_rewards", [])
        old_ddqn_rewards = existing.get("ddqn_rewards", [])

        print(f"  Existing PPO rewards: len={len(ppo_rewards)}, "
              f"first={ppo_rewards[0]:.1f}, last={ppo_rewards[-1]:.1f}")
        print(f"  Old DDQN rewards: len={len(old_ddqn_rewards)}, "
              f"first={old_ddqn_rewards[0]:.1f}, last={old_ddqn_rewards[-1]:.1f}")

        # Retrain DDQN with D14 fix
        new_ddqn_rewards = retrain_ddqn_single(scenario, distribution)

        print(f"\n  New DDQN rewards: len={len(new_ddqn_rewards)}, "
              f"first={new_ddqn_rewards[0]:.1f}, last={new_ddqn_rewards[-1]:.1f}")

        # Compare
        old_first10 = np.mean(old_ddqn_rewards[:10])
        old_last10 = np.mean(old_ddqn_rewards[-10:])
        new_first10 = np.mean(new_ddqn_rewards[:10])
        new_last10 = np.mean(new_ddqn_rewards[-10:])
        print(f"  Old DDQN: first10={old_first10:.1f}, last10={old_last10:.1f}, "
              f"improvement={((old_last10-old_first10)/old_first10*100):+.1f}%")
        print(f"  New DDQN: first10={new_first10:.1f}, last10={new_last10:.1f}, "
              f"improvement={((new_last10-new_first10)/new_first10*100):+.1f}%")

        # Update data
        existing["ddqn_rewards"] = new_ddqn_rewards
        # Update training summary
        if "training_summary" in existing:
            ts = existing["training_summary"]
            ts["ddqn_first"] = float(new_first10)
            ts["ddqn_final"] = float(new_last10)
            ts["ddqn_improvement_pct"] = float((new_last10 - new_first10) / new_first10 * 100)

        # Save checkpoint after each scenario
        with open(results_path, "wb") as f:
            pickle.dump(data, f)
        print(f"  Saved checkpoint to {results_path}")

    # Update summary JSON
    summary_path = Path("results/paper_figures_results.fig11_12_summary.json")
    import json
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
                    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nUpdated summary: {summary_path}")

    print("\n" + "=" * 70)
    print("D14 DDQN retraining complete!")
    print("=" * 70)
    print("\nNext step: Run generate_paper_figures_v2.py --figures 11,12 --skip-training")
    print("to regenerate Fig.11/12 plots from updated results.")


if __name__ == "__main__":
    main()
