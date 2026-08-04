"""D10 fix smoke test: Verify PPO converges faster than DDQN on GB-enhanced framework.

Tests PPO training for 50 episodes on heavy/beta and compares to DDQN smoke test.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import random

from simulation_v4 import CMAEnvironment
from system_model_v3 import create_system
from cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    seed_all(42)

    print("=" * 70)
    print("D10 fix smoke test: PPO training on GB-enhanced MCG-GF-NOMA")
    print("=" * 70)

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    # Use heavy/beta — same as DDQN smoke test
    env = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=50000, distribution="beta",
        total_subframes=500, t_sub=1000,
        reward_mode="paper_e2e_deadline",
        use_gb=True,  # D10 fix: PPO uses GB-enhanced MCG-GF-NOMA
    )

    config = PPOConfig()
    agent = CMAPPOAgent(config)

    print(f"Framework: {type(env.mcg_framework).__name__}")
    print(f"Action dim: {config.action_dim} (3D: N_CTU, N_r, N_GB)")
    print(f"Adaptive LR: {config.adaptive_lr}, threshold: {config.lr_adv_threshold}")
    print(f"Initial LR: {config.learning_rate}")
    print()

    # Train for 50 episodes (quick smoke test)
    rewards = train_cmappo(agent, env, num_episodes=50, verbose=True)

    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    first_10 = np.mean(rewards[:10])
    last_10 = np.mean(rewards[-10:])
    best = np.max(rewards)

    print(f"First 10 episodes avg: {first_10:.2f}")
    print(f"Last 10 episodes avg:  {last_10:.2f}")
    print(f"Best reward:           {best:.2f}")
    print(f"Improvement:           {(last_10 - first_10) / max(1, first_10) * 100:+.1f}%")

    if last_10 > first_10 * 1.05:
        print("STATUS: PASS — PPO shows strong learning (>=5% improvement)")
    elif last_10 > first_10:
        print("STATUS: MARGINAL — PPO shows slight learning (<5% improvement)")
    else:
        print("STATUS: FAIL — PPO shows no learning")

    # Compare to DDQN smoke test (heavy/beta)
    print("\n" + "=" * 70)
    print("PPO vs DDQN comparison (heavy/beta, 50 episodes)")
    print("=" * 70)
    ddqn_first_10 = 6246.00  # From _diag_d10_ddqn_smoke.py
    ddqn_last_10 = 6334.20
    print(f"DDQN: {ddqn_first_10:.0f} -> {ddqn_last_10:.0f} (+{(ddqn_last_10-ddqn_first_10)/ddqn_first_10*100:.1f}%)")
    print(f"PPO:  {first_10:.0f} -> {last_10:.0f} ({(last_10-first_10)/first_10*100:+.1f}%)")
    if last_10 > ddqn_last_10:
        print(f"PPO > DDQN at convergence: +{(last_10-ddqn_last_10)/ddqn_last_10*100:.1f}% (paper L2334-2335)")
    else:
        print(f"WARNING: PPO <= DDQN at convergence (unexpected)")


if __name__ == "__main__":
    main()
