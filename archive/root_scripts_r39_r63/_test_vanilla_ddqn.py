"""Quick test: vanilla DDQN (no D9/D11/D14 enhancements) vs current DDQN.

Vanilla DDQN config:
- hidden_dim=128 (match PPO, not 256)
- batch_size=64 (standard, not 128)
- MSELoss (not HuberLoss)
- No reward scaling (reward_scale=1.0)
- Hard target update (target_update_freq=500, not Polyak soft update)
- lr=5e-4 (original, not 1e-3)

Keeps D6 (centralized Q-learning), D7 (action_dim=64), D8 (epsilon_decay=200)
which are paper-faithful and necessary for learning.

Test: 50 episodes on light-beta scenario. If vanilla DDQN shows any learning
trend (last10 > first10), it can learn. If not, enhancements are necessary.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from cmappo_v3 import MultiAgentDDQN, PPOConfig, train_multi_ddqn
from simulation_v4 import CMAEnvironment, FullSimulationV4
from system_model_v3 import create_system
from generate_paper_figures_v2 import make_sim

def seed_all(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def test_vanilla_ddqn():
    seed_all(42)

    # Light-beta scenario
    num_devices = 10000
    sim = make_sim(
        num_devices=num_devices,
        num_subframes=1000,
        distribution="beta",
        scenario="light",
        t_sub=1000,
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    ddqn_env = CMAEnvironment(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=num_devices,
        distribution="beta",
        total_subframes=1000,
        t_sub=sim.t_sub,
        reward_mode="paper_e2e_deadline",
        use_gb=False,
    )

    ppo_config = PPOConfig()

    # Vanilla DDQN: revert D9/D11/D14 enhancements
    vanilla_agent = MultiAgentDDQN(
        ppo_config,
        learning_rate=5e-4,           # D12 revert: 1e-3 → 5e-4
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_episodes=200,   # D8 keep: paper-faithful
        buffer_capacity=50000,
        target_update_freq=500,       # D11 revert: soft → hard update
        update_every_steps=4,
        reward_scale=1.0,             # D9 revert: 100.0 → 1.0 (no scaling)
        soft_update_tau=0.005,        # ignored with hard update
        ddqn_hidden_dim=128,          # D14 revert: 256 → 128 (match PPO)
    )

    # Override loss function to MSE (D9 revert: HuberLoss → MSELoss)
    import torch.nn as nn
    original_update = vanilla_agent.update

    def vanilla_update(batch_size=64):  # D14 revert: 128 → 64
        vanilla_agent.step_count += 1
        if vanilla_agent.step_count % vanilla_agent.update_every_steps != 0:
            return 0.0

        total_loss = 0
        updated = 0
        for agent_id in range(vanilla_agent.num_agents):
            if len(vanilla_agent.buffers[agent_id]) < batch_size:
                continue
            experiences = vanilla_agent.buffers[agent_id].sample(batch_size)
            states = torch.FloatTensor(np.array([e[0] for e in experiences]))
            actions = torch.LongTensor([e[1] for e in experiences])
            # D9 revert: NO reward scaling
            rewards = torch.FloatTensor([e[2] for e in experiences])
            next_states = torch.FloatTensor(np.array([e[3] for e in experiences]))
            dones = torch.FloatTensor([e[4] for e in experiences])

            current_q = vanilla_agent.q_networks[agent_id](states).gather(1, actions.unsqueeze(1))
            with torch.no_grad():
                next_actions = vanilla_agent.q_networks[agent_id](next_states).argmax(1)
                next_q = vanilla_agent.target_networks[agent_id](next_states).gather(
                    1, next_actions.unsqueeze(1))
                target_q = rewards + vanilla_agent.config.gamma * next_q.squeeze() * (1 - dones)

            # D9 revert: MSELoss instead of HuberLoss
            loss = nn.MSELoss()(current_q.squeeze(), target_q)
            vanilla_agent.optimizers[agent_id].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(vanilla_agent.q_networks[agent_id].parameters(), 0.5)
            vanilla_agent.optimizers[agent_id].step()
            total_loss += loss.item()
            updated += 1

        vanilla_agent.update_count += 1
        # D11 revert: Hard target update every target_update_freq steps
        if updated > 0 and vanilla_agent.update_count % vanilla_agent.target_update_freq == 0:
            for i in range(vanilla_agent.num_agents):
                vanilla_agent.target_networks[i].load_state_dict(
                    vanilla_agent.q_networks[i].state_dict()
                )

        return total_loss / max(updated, 1)

    vanilla_agent.update = vanilla_update

    print("Vanilla DDQN config:")
    print(f"  hidden_dim=128, batch_size=64, lr=5e-4")
    print(f"  MSELoss, reward_scale=1.0, hard target update (freq=500)")
    print(f"  epsilon_decay=200, centralized Q-learning (D6 keep)")
    print()

    # Train 50 episodes
    rewards = train_multi_ddqn(vanilla_agent, ddqn_env, num_episodes=50, verbose=True)

    first10 = np.mean(rewards[:10])
    last10 = np.mean(rewards[-10:])
    improvement = (last10 - first10) / first10 * 100 if first10 > 0 else 0

    print(f"\n=== Vanilla DDQN Test Results (50 episodes, light-beta) ===")
    print(f"  First 10 avg: {first10:.2f}")
    print(f"  Last 10 avg:  {last10:.2f}")
    print(f"  Improvement:  {improvement:+.2f}%")
    print(f"  Verdict: {'CAN LEARN' if improvement > 0.5 else 'CANNOT LEARN (enhancements needed)'}")

    return rewards

if __name__ == "__main__":
    test_vanilla_ddqn()
