"""Round 37 fix 验证: DDQN epsilon decay 按 episode 衰减."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from cmappo_v3 import MultiAgentDDQN, PPOConfig

# 验证 epsilon decay 按 episode 衰减
agent = MultiAgentDDQN(PPOConfig())
print(f"Initial epsilon: {agent.epsilon}")
print(f"epsilon_decay: {agent.epsilon_decay}")
print(f"epsilon_end: {agent.epsilon_end}")
print()

# 模拟 300 episodes 的 epsilon 衰减
print("Episode | Epsilon")
print("-" * 30)
for ep in range(300):
    if ep % 30 == 0 or ep == 299:
        print(f"  {ep:3d}  | {agent.epsilon:.4f}")
    agent.epsilon = max(agent.epsilon_end, agent.epsilon * agent.epsilon_decay)

print()
print("预期 (Round 37 fix):")
print("  ep 0:   ε = 1.0 (full exploration)")
print("  ep 100: ε ≈ 0.133 (gradual decay)")
print("  ep 200: ε ≈ 0.018 (near greedy)")
print("  ep 230: ε ≈ 0.01 (clipped, mostly greedy)")
print("  ep 299: ε = 0.01 (fully converged)")
print()
print("对比旧实现 (0.995/step, 1000 steps/ep):")
print("  ep 0:   ε = 1.0 (full exploration)")
print("  ep 1:   ε ≈ 0.0067 (clipped at 0.01, fully greedy)")
print("  ep 2+:  ε = 0.01 (no exploration, flat curve)")
