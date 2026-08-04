"""D10 fix smoke test: Verify DDQN can learn on MCG-GF-NOMA framework.

Tests DDQN training for 50 episodes on heavy/beta (highest signal scenario)
and verifies reward increases over time.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import random

from simulation_v4 import CMAEnvironment
from system_model_v3 import create_system
from cmappo_v3 import MultiAgentDDQN, PPOConfig, train_multi_ddqn


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    seed_all(42)

    print("=" * 70)
    print("D10 fix smoke test: DDQN training on MCG-GF-NOMA (no GB)")
    print("=" * 70)

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    # Use heavy/beta — highest reward signal per diagnostic
    env = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=50000, distribution="beta",
        total_subframes=500, t_sub=1000,
        reward_mode="paper_e2e_deadline",
        use_gb=False,  # D10 fix: DDQN uses MCG-GF-NOMA (no GB)
    )

    config = PPOConfig()
    agent = MultiAgentDDQN(config)

    print(f"Framework: {type(env.mcg_framework).__name__}")
    print(f"Action dim: {agent.action_dim} (ctu_size={agent.ctu_size} x rep_size={agent.rep_size})")
    print(f"Epsilon decay: {agent.epsilon_decay_episodes} episodes")
    print(f"Target update freq: {agent.target_update_freq}")
    print(f"Reward scale: {agent.reward_scale}")
    print()

    # Train for 50 episodes (quick smoke test)
    rewards = train_multi_ddqn(agent, env, num_episodes=50, verbose=True)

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

    if last_10 > first_10 * 1.02:
        print("STATUS: PASS — DDQN shows learning (>=2% improvement)")
    elif last_10 > first_10:
        print("STATUS: MARGINAL — DDQN shows slight learning (<2% improvement)")
    else:
        print("STATUS: FAIL — DDQN shows no learning")


if __name__ == "__main__":
    main()
