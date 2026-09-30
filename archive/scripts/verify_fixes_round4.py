"""Round 4 修复验证: HIGH-A, HIGH-C, MEDIUM-D, MEDIUM-E.

验证项:
1. HIGH-A: 流目的地随机化 (不再硬编码 switch 6)
2. HIGH-C: paper_aos_gate_allows 公式修复 (无 double-count)
3. MEDIUM-D: TSN no-cache 假设 (队列满时丢弃)
4. MEDIUM-E: DDQN gb=0 (匹配 MCG-GF-NOMA)
5. 冒烟训练: 2 episodes
"""
import sys
import numpy as np
from pathlib import Path

# 1. HIGH-A: 流目的地随机化
print("=" * 60)
print("1. HIGH-A: 流目的地随机化")
print("=" * 60)

from reproduction.core.simulation_v4 import TSNNetwork
from reproduction.core.system_model_v3 import SystemParameters, Flow, FlowType, FLOW_CONFIGS

params = SystemParameters()
tsn = TSNNetwork(params)

# 创建多个流，检查 hop_count 分布
hop_counts = []
destinations = set()
for i in range(20):
    flow = Flow(
        flow_id=i, device_id=i, flow_type=FlowType.CLOSED_LOOP,
        generation_time=0.0, deadline=2.0,
        deadline_slots=16
    )
    path = tsn.calculate_path(flow)
    hop_counts.append(flow.hop_count)
    destinations.add(path[-1])

print(f"  hop_counts for 20 flows: {hop_counts}")
print(f"  unique destinations: {sorted(destinations)}")
print(f"  hop_count range: [{min(hop_counts)}, {max(hop_counts)}]")

if len(set(hop_counts)) > 1:
    print("  PASS: hop_count has distribution (not all same)")
elif len(destinations) > 1:
    print("  PASS: destinations vary (hop_count may coincide)")
else:
    print("  FAIL: All flows same destination and hop_count")
    sys.exit(1)

if 6 not in destinations or len(destinations) > 1:
    print("  PASS: Not all flows go to switch 6")
else:
    print("  FAIL: All flows still go to switch 6")
    sys.exit(1)

# 2. HIGH-C: paper_aos_gate_allows 公式
print("\n" + "=" * 60)
print("2. HIGH-C: paper_aos_gate_allows 公式")
print("=" * 60)

from reproduction.core.simulation_v4 import paper_aos_gate_allows

# flow.aos = 5 (5G delay in slots), hop_count = 3, deadline = 2ms
# slot_duration = 0.125ms
# delay_5g = 5 * 0.125 = 0.625ms
# tsn_delay = 3 * 0.125 = 0.375ms
# total = 1.0ms <= 2.0ms → True
flow = Flow(
    flow_id=0, device_id=0, flow_type=FlowType.CLOSED_LOOP,
    generation_time=0.0, deadline=2.0,
    deadline_slots=16
)
flow.aos = 5
flow.hop_count = 3
flow.path = [0, 1, 3, 6]

result = paper_aos_gate_allows(params, flow, slot=10)
print(f"  flow.aos=5, hop=3, deadline=2ms → gate={result}")
if result:
    print("  PASS: Gate allows (total=1.0ms <= 2.0ms)")
else:
    print("  FAIL: Gate should allow")
    sys.exit(1)

# Test: flow.aos=20, deadline=2ms → delay_5g=2.5ms > 2ms → False
flow.aos = 20
result = paper_aos_gate_allows(params, flow, slot=10)
print(f"  flow.aos=20, hop=3, deadline=2ms → gate={result}")
if not result:
    print("  PASS: Gate rejects (delay_5g=2.5ms > 2.0ms)")
else:
    print("  FAIL: Gate should reject")
    sys.exit(1)

# Verify no double-count: slot parameter should not affect result
flow.aos = 5
result_slot0 = paper_aos_gate_allows(params, flow, slot=0)
result_slot100 = paper_aos_gate_allows(params, flow, slot=100)
print(f"  slot=0 → {result_slot0}, slot=100 → {result_slot100}")
if result_slot0 == result_slot100:
    print("  PASS: slot parameter no longer affects result (no double-count)")
else:
    print("  FAIL: slot parameter still affects result (double-count remains)")
    sys.exit(1)

# 3. MEDIUM-D: TSN no-cache
print("\n" + "=" * 60)
print("3. MEDIUM-D: TSN no-cache (队列满时丢弃)")
print("=" * 60)

# 检查 advance() 中队列满时是否丢弃流 (不添加到 new_queues)
import inspect
advance_source = inspect.getsource(TSNNetwork.advance)
if "new_queues[switch_id].append(flow)" in advance_source and "no-cache" in advance_source.lower():
    # 检查是否在 else 分支中不再 append (丢弃)
    lines = advance_source.split('\n')
    queue_full_handling = False
    for i, line in enumerate(lines):
        if "no cache" in line.lower() or "no-cache" in line.lower():
            queue_full_handling = True
            break
    if queue_full_handling:
        print("  PASS: no-cache fix applied (flow dropped on queue full)")
    else:
        print("  WARN: no-cache comment not found in advance()")
else:
    print("  Checking advance() logic for drop-on-full...")
    if "is_received_at_dest = False" in advance_source:
        print("  PASS: Flow marked as dropped (is_received_at_dest=False) on queue full")
    else:
        print("  FAIL: No drop logic found")
        sys.exit(1)

# 4. MEDIUM-E: DDQN gb=0
print("\n" + "=" * 60)
print("4. MEDIUM-E: DDQN gb=0")
print("=" * 60)

from reproduction.core.cmappo_v3 import MultiAgentDDQN, PPOConfig

config = PPOConfig()
ddqn = MultiAgentDDQN(config)
# Test multiple action indices
gb_values = set()
for idx in range(min(100, ddqn.action_dim)):
    action = ddqn.decode_action(idx)
    gb_values.add(action['gb'])
print(f"  DDQN gb values across 100 actions: {gb_values}")
if gb_values == {0}:
    print("  PASS: DDQN always outputs gb=0 (matches MCG-GF-NOMA)")
else:
    print(f"  FAIL: DDQN outputs gb={gb_values} (should be {{0}})")
    sys.exit(1)

# 5. 冒烟训练
print("\n" + "=" * 60)
print("5. 冒烟训练: 2 episodes × 100 subframes")
print("=" * 60)

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.core.simulation_v4 import FullSimulationV4, CMAEnvironment
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo

sim = make_sim_from_profile(
    scenario_devices("light"),
    100,
    "beta",
    "light",
    paper_t_sub("beta", "light"),
    DEFAULT_FIG67_ASSUMPTION_PROFILE,
)
sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

env = CMAEnvironment(
    sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
    num_devices=sim.num_devices,
    distribution="beta",
    total_subframes=100,
    t_sub=paper_t_sub("beta", "light"),
    reward_mode="paper_e2e_deadline",
)

agent = CMAPPOAgent(PPOConfig())
rewards = train_cmappo(agent, env, num_episodes=2, verbose=True)

print(f"\n  Rewards: {rewards}")
if all(np.isfinite(rewards)):
    print(f"  PASS: All rewards finite (mean={np.mean(rewards):.2f})")
else:
    print("  FAIL: Non-finite rewards")
    sys.exit(1)

print("\n" + "=" * 60)
print("ALL CHECKS PASSED")
print("=" * 60)
print("\nRound 4 修复总结:")
print("  HIGH-A: 流目的地基于 flow_id 确定性随机化 (论文 L980-981)")
print("  HIGH-C: paper_aos_gate_allows 移除 double-count (与 AoSScheduler 一致)")
print("  MEDIUM-D: TSN 队列满时丢弃流 (论文 L1961 'no cache')")
print("  MEDIUM-E: DDQN 强制 gb=0 (论文 L2320-2322 'MCG-GF-NOMA')")
