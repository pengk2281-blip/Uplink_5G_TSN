"""Verify round-2 BUG#4-#7 fixes (train-eval consistency)."""
import numpy as np
import inspect
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
from reproduction.core.simulation_v4 import (
    CMAEnvironment, FullSimulationV4,
    _successful_transmission_count_within_deadline,
    _successful_transmission_count,
)
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.core.system_model_v3 import create_system

# === BUG#4 verify: state order consistency ===
print("=== BUG#4: train-eval state order ===")
params, channel, frame, sic = create_system()
env = CMAEnvironment(
    params, channel, frame, sic,
    num_devices=100, distribution="beta",
    total_subframes=10, t_sub=10,
    reward_mode="paper_e2e_deadline",
)
cg_stats = {
    0: {'collision_ctus': 10, 'idle_ctus': 20, 'singleton_ctus': 30,
        'success_flows': 5, 'failed_flows': 5},
}
# Training path observation
train_obs = env._compute_observations(
    {'collision_ctus': 10, 'idle_ctus': 20, 'singleton_ctus': 30},
    5, 10, cg_stats,
)[0]
print(f"  Training obs:  {train_obs}")
print(f"  Expected:      [10/64, 20/64, 30/64, 5/10, 5/10]")

# Simulate eval path observation (mirrors run_5g_side_comparison_with_agent L1300-1317)
eval_total_ctus = max(1, params.total_ctus)
cg = cg_stats[0]
cg_total_flows = max(1, cg.get('success_flows', 0) + cg.get('failed_flows', 0))
eval_obs = np.array([
    cg.get('collision_ctus', 0) / eval_total_ctus,
    cg.get('idle_ctus', 0) / eval_total_ctus,
    cg.get('singleton_ctus', 0) / eval_total_ctus,
    cg.get('success_flows', 0) / cg_total_flows,
    cg.get('failed_flows', 0) / cg_total_flows
], dtype=np.float32)
print(f"  Eval obs:      {eval_obs}")
bug4_ok = np.allclose(train_obs, eval_obs)
print(f"  BUG#4 (train-eval state order match): {bug4_ok}")

# === BUG#5 verify: default success_metric ===
print("\n=== BUG#5: default success_metric ===")
sig = inspect.signature(FullSimulationV4.run_5g_side_comparison_with_agent)
default_metric = sig.parameters['success_metric'].default
print(f"  Default success_metric: {default_metric}")
bug5_ok = default_metric == "deadline_satisfied"
print(f"  BUG#5 (default=deadline_satisfied): {bug5_ok}")

# === BUG#6 verify: run_training_curves default action_projection_mode ===
print("\n=== BUG#6: run_training_curves default action_projection_mode ===")
from reproduction.entrypoints import generate_paper_figures_v2 as gpf
sig6 = inspect.signature(gpf.run_training_curves)
default_mode = sig6.parameters['action_projection_mode'].default
print(f"  Default action_projection_mode: {default_mode}")
bug6_ok = default_mode == "paper_dynamic_repetition"
print(f"  BUG#6 (default=paper_dynamic_repetition): {bug6_ok}")

# === BUG#7 verify: CMAEnvironment.reset resets cg_configs and tsn_network ===
print("\n=== BUG#7: CMAEnvironment.reset resets cg_configs + tsn_network ===")
env2 = CMAEnvironment(
    params, channel, frame, sic,
    num_devices=100, distribution="beta",
    total_subframes=10, t_sub=10,
    reward_mode="paper_e2e_deadline",
)
# Corrupt state
env2.mcg_framework.cg_configs = [{'fake': True}] * params.num_cgs
env2.tsn_network.switch_queues[0] = ['residual_flow']
env2.tsn_network.flow_progress[99] = 5
# Reset
env2.reset()
default_configs = frame.get_cg_configurations()
bug7a_ok = env2.mcg_framework.cg_configs == default_configs
bug7b_ok = len(env2.tsn_network.switch_queues[0]) == 0 and len(env2.tsn_network.flow_progress) == 0
print(f"  cg_configs reset to default: {bug7a_ok}")
print(f"  tsn_network reset (empty queues): {bug7b_ok}")
print(f"  BUG#7 (reset state cleanup): {bug7a_ok and bug7b_ok}")

# === Quick smoke test: 2-episode training with new fixes ===
print("\n=== Smoke test: 2-episode training ===")
sim = make_sim_from_profile(
    scenario_devices("light"),
    50,  # short subframes
    "beta",
    "light",
    paper_t_sub("beta", "light"),
)
sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
results = sim.run_cma_ppo_training(
    num_episodes=2,
    total_subframes=50,
    auto_evaluate=False,
    reward_mode="paper_e2e_deadline",
    action_projection_mode="paper_dynamic_repetition",
    skip_ddqn=True,
)
rewards = results['cmappo_rewards']
print(f"  Training rewards: {rewards}")
smoke_ok = all(np.isfinite(r) for r in rewards) and len(rewards) == 2
print(f"  Smoke test (2 episodes, finite rewards): {smoke_ok}")

# === Summary ===
print("\n=== Summary ===")
all_ok = bug4_ok and bug5_ok and bug6_ok and (bug7a_ok and bug7b_ok) and smoke_ok
print(f"  All round-2 fixes verified: {all_ok}")
