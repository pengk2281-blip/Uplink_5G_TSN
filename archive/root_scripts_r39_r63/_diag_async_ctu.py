"""Test ASYMMETRIC CTU allocations to see if they give more reward variation.

The previous diagnostic showed only 0.8% reward variation for DDQN,
but all tested configs had UNIFORM CTU allocation (all agents same value
-> projected to 16/16/16/16 by Sigma=64 constraint).

This test checks if ASYMMETRIC allocations (agents output different values)
give more reward variation, which would mean the DDQN CAN learn through
coordinated asymmetric CTU allocation.
"""

import sys
import os
import numpy as np
import torch
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from simulation_v4 import CMAEnvironment
from system_model_v3 import create_system


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def test_config(env, actions, num_runs=3):
    """Test a configuration with multiple seeds and return mean reward."""
    rewards = []
    for run in range(num_runs):
        seed_all(42 + run)
        env.reset()
        total_reward = 0
        done = False
        while not done:
            _, reward, done, _ = env.step(actions)
            total_reward += reward
        rewards.append(total_reward)
    return np.mean(rewards), np.std(rewards)


def run_test(scenario="light", distribution="beta", num_subframes=500):
    """Run asymmetric CTU allocation test."""
    seed_all(42)

    num_devices = 10000 if scenario == "light" else 50000

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    env = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=num_devices, distribution=distribution,
        total_subframes=num_subframes, t_sub=1000,
        reward_mode="paper_e2e_deadline",
    )

    # ASYMMETRIC configurations (agents output DIFFERENT values)
    configs = [
        # Uniform baselines
        ("Uniform 16/16/16/16, REP=2, GB=0",
         [{"ctu": 16, "repetition": 2, "gb": 0}] * 4),
        ("Uniform 1/1/1/1, REP=2, GB=0",
         [{"ctu": 1, "repetition": 2, "gb": 0}] * 4),

        # Asymmetric: one CG gets more CTUs
        ("CG0-heavy: 16/1/1/1, REP=2, GB=0",
         [{"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0}]),
        ("CG3-heavy: 1/1/1/16, REP=2, GB=0",
         [{"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 0}]),

        # Asymmetric: two CGs get more
        ("Split 16/1/16/1, REP=2, GB=0",
         [{"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0}]),
        ("Split 1/16/1/16, REP=2, GB=0",
         [{"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 1, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 0}]),

        # REP variations (asymmetric REP)
        ("Uniform 16/16/16/16, REP=1/2/3/4, GB=0",
         [{"ctu": 16, "repetition": 1, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 3, "gb": 0},
          {"ctu": 16, "repetition": 4, "gb": 0}]),
        ("Uniform 16/16/16/16, REP=4/3/2/1, GB=0",
         [{"ctu": 16, "repetition": 4, "gb": 0},
          {"ctu": 16, "repetition": 3, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 1, "gb": 0}]),

        # GB variations (PPO-like, for comparison)
        ("Uniform 16/16/16/16, REP=2, GB=0/1/2/3",
         [{"ctu": 16, "repetition": 2, "gb": 0},
          {"ctu": 16, "repetition": 2, "gb": 1},
          {"ctu": 16, "repetition": 2, "gb": 2},
          {"ctu": 16, "repetition": 2, "gb": 3}]),
        ("Uniform 16/16/16/16, REP=2, GB=3/3/3/3 (max)",
         [{"ctu": 16, "repetition": 2, "gb": 3}] * 4),
    ]

    print("=" * 80)
    print(f"ASYMMETRIC CTU ALLOCATION TEST")
    print(f"Scenario: {scenario}, Distribution: {distribution}, Subframes: {num_subframes}")
    print("=" * 80)

    results = []
    for name, actions in configs:
        mean_r, std_r = test_config(env, actions, num_runs=3)
        results.append((name, mean_r, std_r))
        print(f"  {name:55s}: {mean_r:.0f} +/- {std_r:.0f}")

    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    ddqn_results = [(n, m, s) for n, m, s in results if "GB=0" in n and "GB=" not in n.split(",")[-1].strip()]
    # Actually, let's separate by GB presence
    ddqn_results = [(n, m, s) for n, m, s in results if "GB=0" in n and "GB=0/1/2/3" not in n and "GB=3/3/3/3" not in n]
    ppo_results = [(n, m, s) for n, m, s in results if "GB=0/1/2/3" in n or "GB=3/3/3/3" in n]

    if ddqn_results:
        ddqn_means = [m for _, m, _ in ddqn_results]
        print(f"\nDDQN (GB=0) results:")
        print(f"  Min: {min(ddqn_means):.0f} ({ddqn_results[np.argmin(ddqn_means)][0]})")
        print(f"  Max: {max(ddqn_means):.0f} ({ddqn_results[np.argmax(ddqn_means)][0]})")
        print(f"  Spread: {max(ddqn_means) - min(ddqn_means):.0f} ({(max(ddqn_means) - min(ddqn_means)) / min(ddqn_means) * 100:.1f}%)")

    if ppo_results:
        ppo_means = [m for _, m, _ in ppo_results]
        print(f"\nPPO (GB>0) results:")
        print(f"  Min: {min(ppo_means):.0f}")
        print(f"  Max: {max(ppo_means):.0f}")
        print(f"  Spread: {max(ppo_means) - min(ppo_means):.0f} ({(max(ppo_means) - min(ppo_means)) / min(ppo_means) * 100:.1f}%)")

    if ddqn_results and ppo_results:
        ddqn_max = max(ddqn_means)
        ppo_max = max(ppo_means)
        print(f"\nGB contribution: {(ppo_max - ddqn_max) / ddqn_max * 100:.1f}%")

    # Check if asymmetric CTU helps
    uniform_results = [(n, m, s) for n, m, s in ddqn_results if "Uniform" in n]
    asymmetric_results = [(n, m, s) for n, m, s in ddqn_results if "Uniform" not in n]
    if uniform_results and asymmetric_results:
        uniform_mean = np.mean([m for _, m, _ in uniform_results])
        asym_mean = np.mean([m for _, m, _ in asymmetric_results])
        print(f"\nUniform CTU avg:   {uniform_mean:.0f}")
        print(f"Asymmetric CTU avg: {asym_mean:.0f}")
        print(f"Difference: {asym_mean - uniform_mean:.0f} ({(asym_mean - uniform_mean) / uniform_mean * 100:.1f}%)")

    return results


if __name__ == "__main__":
    print("=" * 80)
    print("TEST 1: Light scenario, Beta distribution")
    print("=" * 80)
    run_test("light", "beta", num_subframes=500)

    print("\n\n")
    print("=" * 80)
    print("TEST 2: Heavy scenario, Beta distribution")
    print("=" * 80)
    run_test("heavy", "beta", num_subframes=500)

    print("\n\n")
    print("=" * 80)
    print("TEST 3: Heavy scenario, Poisson distribution")
    print("=" * 80)
    run_test("heavy", "poisson", num_subframes=500)
