"""Round 37 fix: 快速计时测试 - 估算单 episode 训练时间."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from simulation_v4 import CMAEnvironment
from cmappo_v3 import CMAPPOAgent, PPOConfig


def time_one_episode(distribution="beta", scenario="light"):
    sim = make_sim_from_profile(
        scenario_devices(scenario), 1000, distribution, scenario,
        paper_t_sub(distribution, scenario), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    env = CMAEnvironment(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices, distribution=distribution,
        total_subframes=1000, t_sub=sim.t_sub, reward_mode="paper_e2e_deadline",
    )
    agent = CMAPPOAgent(PPOConfig())

    start = time.time()
    obs = env.reset()
    total_reward = 0
    step = 0
    while True:
        actions, _, _ = agent.select_actions(obs)
        obs, reward, done, _ = env.step(agent.decode_actions(actions))
        total_reward += reward
        step += 1
        if done:
            break
    elapsed = time.time() - start
    print(f"\n{scenario}_{distribution}: {elapsed:.2f}s for {step} steps "
          f"({elapsed/step*1000:.1f}ms/step)")
    print(f"  Total reward: {total_reward}")
    print(f"  Estimated 300 episodes: {elapsed * 300 / 60:.1f} min")
    return elapsed


if __name__ == "__main__":
    print("Round 37 fix: 计时测试 (单 episode, 1000 subframes)")
    t_light = time_one_episode("beta", "light")
    t_heavy = time_one_episode("beta", "heavy")
    total_min = (t_light + t_heavy) * 300 * 2 / 60  # ×2 for beta+poisson
    print(f"\n总估算 (4 models × 300 episodes): {total_min:.1f} min = {total_min/60:.1f} hours")
