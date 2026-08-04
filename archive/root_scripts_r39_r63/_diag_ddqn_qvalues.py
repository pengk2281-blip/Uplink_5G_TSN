"""Diagnostic: Why does DDQN show 0% learning in Fig.11/12?

Hypothesis: Q-values are too flat (all similar) so argmax is arbitrary.
This script measures:
1. Q-value spread (max - min) over training
2. Whether argmax changes over training
3. Loss trajectory
4. Reward signal-to-noise ratio (action effect vs environmental noise)
"""

import sys
import os
import numpy as np
import torch
import random
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from cmappo_v3 import MultiAgentDDQN, CMAPPOAgent, PPOConfig, train_multi_ddqn, train_cmappo
from simulation_v4 import CMAEnvironment
from system_model_v3 import create_system


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def diagnose_ddqn_qvalues(num_episodes=50, num_subframes=200):
    """Run DDQN for a few episodes and track Q-value behavior."""
    seed_all(42)

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    env = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=10000, distribution="beta",
        total_subframes=num_subframes, t_sub=1000,
        reward_mode="paper_e2e_deadline",
    )

    config = PPOConfig()
    agent = MultiAgentDDQN(config)

    # Fixed probe state (zero state) to track Q-values over training
    probe_state = np.zeros(config.state_dim * config.num_agents, dtype=np.float32)

    print("=" * 70)
    print("DDQN Q-VALUE DIAGNOSTIC")
    print("=" * 70)
    print(f"Episodes: {num_episodes}, Subframes/episode: {num_subframes}")
    print(f"Action dim: {agent.action_dim} (16 CTU x 4 rep)")
    print(f"Global state dim: {config.state_dim * config.num_agents}")
    print(f"Learning rate: 5e-4, gamma: {config.gamma}")
    print(f"Reward scale: {agent.reward_scale}")
    print(f"Target update freq: {agent.target_update_freq}")
    print()

    episode_rewards = []
    q_spreads = []  # max(Q) - min(Q) for probe state
    q_argmaxes = []  # argmax(Q) for probe state
    losses = []

    for episode in range(num_episodes):
        observations = env.reset()
        total_reward = 0
        done = False
        ep_losses = []

        while not done:
            global_state = np.concatenate(observations)
            action_indices = []
            action_dicts = []
            for aid in range(agent.num_agents):
                idx = agent.select_action(aid, global_state)
                action_indices.append(idx)
                action_dicts.append(agent.decode_action(idx))

            next_observations, reward, done, info = env.step(action_dicts)
            next_global_state = np.concatenate(next_observations)

            for aid in range(agent.num_agents):
                agent.buffers[aid].push(
                    global_state, action_indices[aid],
                    reward, next_global_state, done, 0, 0
                )

            loss = agent.update()
            if loss > 0:
                ep_losses.append(loss)

            total_reward += reward
            observations = next_observations

        # Epsilon decay
        progress = min(1.0, episode / max(1, agent.epsilon_decay_episodes))
        agent.epsilon = max(agent.epsilon_end,
                            agent.epsilon_start - (agent.epsilon_start - agent.epsilon_end) * progress)

        episode_rewards.append(total_reward)

        # Probe Q-values for agent 0
        with torch.no_grad():
            probe_tensor = torch.FloatTensor(probe_state).unsqueeze(0)
            q_vals = agent.q_networks[0](probe_tensor).squeeze().numpy()
            q_spread = q_vals.max() - q_vals.min()
            q_argmax = q_vals.argmax()
            q_spreads.append(q_spread)
            q_argmaxes.append(q_argmax)

        avg_loss = np.mean(ep_losses) if ep_losses else 0
        losses.append(avg_loss)

        if (episode + 1) % 10 == 0:
            avg_r = np.mean(episode_rewards[-10:])
            print(f"Ep {episode+1}/{num_episodes}: reward={total_reward:.0f} "
                  f"avg10={avg_r:.1f} eps={agent.epsilon:.3f} "
                  f"Q_spread={q_spread:.4f} Q_argmax={q_argmax} "
                  f"loss={avg_loss:.4f}")

    # Final analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    # 1. Q-value spread trajectory
    print("\n1. Q-VALUE SPREAD (max - min) for probe state:")
    print(f"   Episode 1:  {q_spreads[0]:.6f}")
    print(f"   Episode 25: {q_spreads[min(24, len(q_spreads)-1)]:.6f}")
    print(f"   Episode 50: {q_spreads[-1]:.6f}")
    print(f"   Trend: {'INCREASING (learning)' if q_spreads[-1] > q_spreads[0] * 1.5 else 'FLAT (not learning)'}")

    # 2. Argmax stability
    unique_argmaxes = set(q_argmaxes)
    print(f"\n2. ARGMAX STABILITY: {len(unique_argmaxes)} unique argmax values over {num_episodes} episodes")
    print(f"   Argmax values: {sorted(unique_argmaxes)[:10]}...")
    if len(unique_argmaxes) <= 2:
        print("   WARNING: argmax stuck on 1-2 actions — Q-values too flat!")

    # 3. Loss trajectory
    print(f"\n3. LOSS TRAJECTORY:")
    print(f"   Episode 1:  {losses[0]:.6f}")
    print(f"   Episode 25: {losses[min(24, len(losses)-1)]:.6f}")
    print(f"   Episode 50: {losses[-1]:.6f}")
    print(f"   Trend: {'DECREASING (learning)' if losses[-1] < losses[0] * 0.5 else 'FLAT (not converging)'}")

    # 4. Reward signal-to-noise
    rewards_arr = np.array(episode_rewards)
    print(f"\n4. REWARD SIGNAL-TO-NOISE:")
    print(f"   Mean reward: {rewards_arr.mean():.1f}")
    print(f"   Std reward:  {rewards_arr.std():.1f}")
    print(f"   CV (std/mean): {rewards_arr.std()/rewards_arr.mean():.4f}")
    print(f"   First 10 avg: {rewards_arr[:10].mean():.1f}")
    print(f"   Last 10 avg:  {rewards_arr[-10:].mean():.1f}")
    print(f"   Improvement: {(rewards_arr[-10:].mean() - rewards_arr[:10].mean()):.1f}")

    # 5. Q-value distribution at end
    with torch.no_grad():
        probe_tensor = torch.FloatTensor(probe_state).unsqueeze(0)
        q_vals = agent.q_networks[0](probe_tensor).squeeze().numpy()
    print(f"\n5. FINAL Q-VALUE DISTRIBUTION (agent 0, probe state):")
    print(f"   Min:    {q_vals.min():.6f}")
    print(f"   Max:    {q_vals.max():.6f}")
    print(f"   Mean:   {q_vals.mean():.6f}")
    print(f"   Std:    {q_vals.std():.6f}")
    print(f"   Spread: {q_vals.max() - q_vals.min():.6f}")
    print(f"   Top-5 Q-values: {sorted(q_vals, reverse=True)[:5]}")
    print(f"   Top-5 actions:  {sorted(range(len(q_vals)), key=lambda i: q_vals[i], reverse=True)[:5]}")

    # 6. Sample Q-values for different states from buffer
    print(f"\n6. Q-VALUES FOR BUFFER STATES (agent 0):")
    if len(agent.buffers[0]) >= 5:
        sample = list(agent.buffers[0].buffer)[-5:]
        for i, (s, a, r, ns, d, _, _) in enumerate(sample):
            with torch.no_grad():
                s_tensor = torch.FloatTensor(s).unsqueeze(0)
                q = agent.q_networks[0](s_tensor).squeeze().numpy()
            print(f"   State {i}: reward={r:.1f}, action={a}, "
                  f"Q[action]={q[a]:.4f}, Q_max={q.max():.4f}, "
                  f"Q_spread={q.max()-q.min():.4f}")

    return episode_rewards, q_spreads, q_argmaxes, losses


def diagnose_reward_signal_strength(num_subframes=500):
    """Measure how much action choice affects reward.

    Tests: for the same flow arrival pattern, how much does reward vary
    when we use different fixed action configurations?
    """
    seed_all(42)

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    env = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=10000, distribution="beta",
        total_subframes=num_subframes, t_sub=1000,
        reward_mode="paper_e2e_deadline",
    )

    # Test different fixed action configurations
    configs = [
        ("CTU=1,REP=1,GB=0 (min)", [{"ctu": 1, "repetition": 1, "gb": 0}] * 4),
        ("CTU=8,REP=2,GB=0 (mid)", [{"ctu": 8, "repetition": 2, "gb": 0}] * 4),
        ("CTU=16,REP=4,GB=0 (max)", [{"ctu": 16, "repetition": 4, "gb": 0}] * 4),
        ("CTU=16,REP=1,GB=0", [{"ctu": 16, "repetition": 1, "gb": 0}] * 4),
        ("CTU=1,REP=4,GB=0", [{"ctu": 1, "repetition": 4, "gb": 0}] * 4),
        ("CTU=16,REP=4,GB=3 (PPO-like)", [{"ctu": 16, "repetition": 4, "gb": 3}] * 4),
        ("CTU=8,REP=2,GB=2 (PPO-mid)", [{"ctu": 8, "repetition": 2, "gb": 2}] * 4),
    ]

    print("\n" + "=" * 70)
    print("REWARD SIGNAL STRENGTH DIAGNOSTIC")
    print("=" * 70)
    print(f"Subframes: {num_subframes}")
    print()

    results = {}
    for name, actions in configs:
        seed_all(42)  # Same flow arrivals for fair comparison
        env.reset()
        total_reward = 0
        done = False
        while not done:
            _, reward, done, _ = env.step(actions)
            total_reward += reward
        results[name] = total_reward
        print(f"  {name:40s}: reward = {total_reward:.0f}")

    rewards_ddqn = [v for k, v in results.items() if "GB=0" in k]
    rewards_ppo = [v for k, v in results.items() if "GB=0" not in k]

    print(f"\n  DDQN (GB=0) range: {min(rewards_ddqn):.0f} - {max(rewards_ddqn):.0f} "
          f"(spread = {max(rewards_ddqn) - min(rewards_ddqn):.0f})")
    print(f"  PPO  (GB>0) range: {min(rewards_ppo):.0f} - {max(rewards_ppo):.0f} "
          f"(spread = {max(rewards_ppo) - min(rewards_ppo):.0f})")
    print(f"\n  DDQN action effect: {(max(rewards_ddqn) - min(rewards_ddqn)) / min(rewards_ddqn) * 100:.1f}%")
    print(f"  PPO  action effect: {(max(rewards_ppo) - min(rewards_ppo)) / min(rewards_ppo) * 100:.1f}%")
    print(f"  GB contribution:    {(max(rewards_ppo) - max(rewards_ddqn)) / max(rewards_ddqn) * 100:.1f}%")

    return results


if __name__ == "__main__":
    print("Phase 1: Diagnose reward signal strength (action effect on reward)")
    print("-" * 70)
    diagnose_reward_signal_strength(num_subframes=300)

    print("\n\n")
    print("Phase 2: Diagnose DDQN Q-value behavior (50 episodes)")
    print("-" * 70)
    diagnose_ddqn_qvalues(num_episodes=50, num_subframes=200)
