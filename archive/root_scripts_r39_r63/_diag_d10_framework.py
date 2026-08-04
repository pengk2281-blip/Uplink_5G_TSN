"""D10 fix verification: confirm DDQN uses MCG-GF-NOMA (no GB) and PPO uses GB-enhanced.

Tests:
1. CMAEnvironment(use_gb=True) uses GBEnhancedMCGGFNOMA
2. CMAEnvironment(use_gb=False) uses MCGGFNOMANoGB
3. DDQN env gives lower reward than PPO env (no GB benefit)
4. Step/reset work without errors on both envs
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import random

from simulation_v4 import CMAEnvironment
from system_model_v3 import create_system
from mcg_gf_noma_v3 import GBEnhancedMCGGFNOMA, MCGGFNOMANoGB


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def quick_test(scenario="light", distribution="beta", num_subframes=200):
    """Quick smoke test of both envs."""
    seed_all(42)
    num_devices = 10000 if scenario == "light" else 50000

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    # Default actions (uniform 16/16/16/16, REP=2, GB=2 for PPO; GB=0 for DDQN)
    ppo_actions = [{"ctu": 16, "repetition": 2, "gb": 2} for _ in range(4)]
    ddqn_actions = [{"ctu": 16, "repetition": 2, "gb": 0} for _ in range(4)]

    print(f"\n=== {scenario}/{distribution} ===")

    # PPO env (GB-enhanced)
    env_ppo = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=num_devices, distribution=distribution,
        total_subframes=num_subframes, t_sub=1000,
        reward_mode="paper_e2e_deadline",
        use_gb=True,
    )
    print(f"  PPO env framework: {type(env_ppo.mcg_framework).__name__}")
    assert isinstance(env_ppo.mcg_framework, GBEnhancedMCGGFNOMA), "PPO env should use GBEnhancedMCGGFNOMA"

    seed_all(42)
    obs = env_ppo.reset()
    total_reward_ppo = 0
    done = False
    while not done:
        obs, reward, done, _ = env_ppo.step(ppo_actions)
        total_reward_ppo += reward
    print(f"  PPO reward (GB-enhanced): {total_reward_ppo}")

    # DDQN env (MCG-GF-NOMA, no GB)
    env_ddqn = CMAEnvironment(
        params, channel_model, frame_structure, sic_decoder,
        num_devices=num_devices, distribution=distribution,
        total_subframes=num_subframes, t_sub=1000,
        reward_mode="paper_e2e_deadline",
        use_gb=False,
    )
    print(f"  DDQN env framework: {type(env_ddqn.mcg_framework).__name__}")
    assert isinstance(env_ddqn.mcg_framework, MCGGFNOMANoGB), "DDQN env should use MCGGFNOMANoGB"

    seed_all(42)
    obs = env_ddqn.reset()
    total_reward_ddqn = 0
    done = False
    while not done:
        obs, reward, done, _ = env_ddqn.step(ddqn_actions)
        total_reward_ddqn += reward
    print(f"  DDQN reward (no GB): {total_reward_ddqn}")

    # Verify PPO > DDQN (paper L2334-2335: PPO achieves greater reward)
    diff_pct = (total_reward_ppo - total_reward_ddqn) / max(1, total_reward_ddqn) * 100
    print(f"  PPO > DDQN gap: +{diff_pct:.1f}%")
    if diff_pct > 0:
        print(f"  PASS: PPO > DDQN (paper-faithful)")
    else:
        print(f"  WARN: DDQN >= PPO (unexpected, may need investigation)")

    return total_reward_ppo, total_reward_ddqn


if __name__ == "__main__":
    print("=" * 70)
    print("D10 FIX VERIFICATION: Framework switching for DDQN baseline")
    print("=" * 70)

    results = []
    for scenario in ["light", "heavy"]:
        for dist in ["beta", "poisson"]:
            r = quick_test(scenario, dist, num_subframes=300)
            results.append((scenario, dist, r))

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Scenario':<15} {'Dist':<10} {'PPO':<10} {'DDQN':<10} {'Gap%':<10} {'Status':<10}")
    for sc, dist, (ppo, ddqn) in results:
        gap = (ppo - ddqn) / max(1, ddqn) * 100
        status = "PASS" if gap > 0 else "FAIL"
        print(f"{sc:<15} {dist:<10} {ppo:<10} {ddqn:<10} {gap:>+.1f}%   {status}")
