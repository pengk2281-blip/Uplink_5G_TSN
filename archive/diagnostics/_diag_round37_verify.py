"""Round 37 fix 验证: 确认 P0 fix 还原后 DDQN reward 不再为 0.

测试场景: light_beta, 50 subframes (快速诊断)
预期:
  - DDQN (gb=0) reward > 0 (之前永远为 0)
  - PPO reward 恢复正常量级 (之前严重低估)
  - 两者都使用理论 TSN 延迟 (Eq.10) 进行 deadline 检查
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from simulation_v4 import FullSimulationV4, CMAEnvironment
from cmappo_v3 import CMAPPOAgent, MultiAgentDDQN, PPOConfig


def run_quick_test(distribution: str = "beta", scenario: str = "light",
                   num_subframes: int = 50):
    """快速测试 DDQN 和 PPO 的 reward 是否都 > 0."""
    print(f"\n{'='*60}")
    print(f"测试: {scenario}_{distribution}, {num_subframes} subframes")
    print(f"{'='*60}")

    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    # 创建环境
    env = CMAEnvironment(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices,
        distribution=sim.distribution,
        total_subframes=num_subframes,
        t_sub=sim.t_sub,
        reward_mode="paper_e2e_deadline",
    )

    # 测试 PPO
    print("\n--- PPO 测试 ---")
    ppo_config = PPOConfig()
    ppo_agent = CMAPPOAgent(ppo_config)
    obs = env.reset()
    ppo_total_reward = 0
    ppo_steps = 0
    ppo_nonzero_steps = 0
    while True:
        actions, _, _ = ppo_agent.select_actions(obs)
        action_dicts = ppo_agent.decode_actions(actions)
        obs, reward, done, info = env.step(action_dicts)
        ppo_total_reward += reward
        ppo_steps += 1
        if reward > 0:
            ppo_nonzero_steps += 1
        if done:
            break
    print(f"PPO total reward: {ppo_total_reward}")
    print(f"PPO non-zero steps: {ppo_nonzero_steps}/{ppo_steps}")
    print(f"PPO avg reward/step: {ppo_total_reward/ppo_steps:.2f}")
    print(f"PPO info sample: success_5g={info.get('success_5g', 0)}, "
          f"arrived={info.get('arrived_flows', 0)}")

    # 测试 DDQN
    print("\n--- DDQN 测试 ---")
    env2 = CMAEnvironment(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices,
        distribution=sim.distribution,
        total_subframes=num_subframes,
        t_sub=sim.t_sub,
        reward_mode="paper_e2e_deadline",
    )
    ddqn_agent = MultiAgentDDQN(ppo_config)
    obs = env2.reset()
    ddqn_total_reward = 0
    ddqn_steps = 0
    ddqn_nonzero_steps = 0
    while True:
        action_indices = []
        action_dicts = []
        for aid in range(ddqn_agent.num_agents):
            idx = ddqn_agent.select_action(aid, obs[aid])
            action_indices.append(idx)
            action_dicts.append(ddqn_agent.decode_action(idx))
        obs, reward, done, info = env2.step(action_dicts)
        ddqn_total_reward += reward
        ddqn_steps += 1
        if reward > 0:
            ddqn_nonzero_steps += 1
        if done:
            break
    print(f"DDQN total reward: {ddqn_total_reward}")
    print(f"DDQN non-zero steps: {ddqn_nonzero_steps}/{ddqn_steps}")
    print(f"DDQN avg reward/step: {ddqn_total_reward/ddqn_steps:.2f}")
    print(f"DDQN info sample: success_5g={info.get('success_5g', 0)}, "
          f"arrived={info.get('arrived_flows', 0)}")

    # 验证结果
    print(f"\n{'='*60}")
    print("验证结果:")
    print(f"{'='*60}")
    ppo_ok = ppo_total_reward > 0 and ppo_nonzero_steps > 0
    ddqn_ok = ddqn_total_reward > 0 and ddqn_nonzero_steps > 0
    print(f"  PPO  reward > 0: {'PASS' if ppo_ok else 'FAIL'} "
          f"(total={ppo_total_reward}, nonzero_steps={ppo_nonzero_steps})")
    print(f"  DDQN reward > 0: {'PASS' if ddqn_ok else 'FAIL'} "
          f"(total={ddqn_total_reward}, nonzero_steps={ddqn_nonzero_steps})")

    if ppo_ok and ddqn_ok:
        ratio = ppo_total_reward / max(ddqn_total_reward, 1e-6)
        print(f"  PPO/DDQN reward ratio: {ratio:.2f}")
        print(f"\n  Round 37 fix 验证通过: DDQN reward 不再为 0")
        print(f"  (论文 Fig.11/12 预期: PPO > DDQN, 两者都 > 0)")
        return True
    else:
        print(f"\n  验证失败: 需要进一步排查")
        return False


if __name__ == "__main__":
    success = run_quick_test()
    sys.exit(0 if success else 1)
