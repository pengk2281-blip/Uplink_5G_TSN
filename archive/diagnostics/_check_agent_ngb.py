"""检查 agent 在各场景下选择的 N_GB 值."""
import numpy as np
import torch
from pathlib import Path
from cmappo_v3 import CMAPPOAgent, PPOConfig
from system_model_v3 import create_system

np.random.seed(42)

params, _, _, _ = create_system()
params.cmappo_action_projection_mode = "paper_dynamic_repetition"

scenarios = [
    ("light", "beta", "Light Beta"),
    ("light", "poisson", "Light Poisson"),
    ("heavy", "beta", "Heavy Beta"),
    ("heavy", "poisson", "Heavy Poisson"),
]

print("=" * 80)
print("Agent N_GB 选择诊断")
print("=" * 80)

for scen, dist, label in scenarios:
    model_path = Path(f"models/cmappo_{scen}_{dist}.pt")
    if not model_path.exists():
        print(f"\n{label}: model not found at {model_path}")
        continue

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))

    # 模拟几个不同的状态来获取 agent 的动作
    print(f"\n--- {label} ---")
    n_gb_values = []
    for trial in range(20):
        # 创建一个典型的状态 (Heavy 场景有更多 collision)
        if scen == "heavy":
            state = np.random.rand(agent.state_dim) * 50  # Heavy: 高负载
        else:
            state = np.random.rand(agent.state_dim) * 10  # Light: 低负载

        action = agent.select_action(state, deterministic=True)
        if hasattr(action, 'numpy'):
            action = action.numpy()
        action = np.atleast_1d(action)

        # 解析动作 (假设 4 个 CG, 每个 4 维)
        num_cgs = 4
        action_per_cg = len(action) // num_cgs if len(action) >= num_cgs else 1

        gb_values = []
        for cg in range(num_cgs):
            if action_per_cg >= 4:
                gb_idx = cg * action_per_cg + 3  # N_GB is 4th action
                gb_val = int(action[gb_idx])
                gb_values.append(gb_val)

        n_gb_values.append(sum(gb_values))
        if trial < 5:
            print(f"  Trial {trial}: action={action[:8]}... N_GB per CG={gb_values}, total={sum(gb_values)}")

    print(f"  N_GB total: mean={np.mean(n_gb_values):.1f}, min={min(n_gb_values)}, max={max(n_gb_values)}")
    print(f"  With polling=16: GB capacity ≈ {np.mean(n_gb_values) * 4:.0f} (ctu_density=4)")
    print(f"  With polling=1:  GB capacity ≈ {np.mean(n_gb_values) * 1:.0f}")
