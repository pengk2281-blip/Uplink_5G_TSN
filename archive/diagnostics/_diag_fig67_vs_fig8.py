"""诊断 Fig.6/7 vs Fig.8 计数差异和 N_GB 值."""
import numpy as np
import copy
from system_model_v3 import create_system, Flow
from mcg_gf_noma_v3 import create_mcg_frameworks
from simulation_v4 import FlowGenerator, _clone_flows, fig67_success_count, _successful_transmission_count_within_deadline
from cmappo_v3 import CMAPPOAgent, PPOConfig
from collections import deque
from pathlib import Path

np.random.seed(42)

# Heavy Poisson (匹配的 场景)
scenario, dist = "heavy", "poisson"
num_subframes = 200  # 缩短以加快诊断
num_devices = 50000

params, channel_model, frame_structure, sic_decoder = create_system()
params.cmappo_action_projection_mode = "paper_dynamic_repetition"

# 加载 agent
config = PPOConfig()
agent = CMAPPOAgent(config)
agent.load(f"models/cmappo_{scenario}_{dist}.pt")

frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
fg = FlowGenerator(params, channel_model, num_devices, dist, 1000)

# 初始化观测历史
history_length = 4
obs_history = [deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length) for _ in range(params.num_cgs)]
zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
observations = []
for cg_id in range(params.num_cgs):
    obs_history[cg_id].append(zero_obs[cg_id])
    observations.append(np.concatenate(list(obs_history[cg_id])))

# 统计
gb_bs_decoded = 0  # BS 解码成功数
gb_deadline_ok = 0  # deadline 满足数 (Fig.6/7 口径)
gb_tsn_eligible = 0  # remaining_deadline > 0 (Fig.8 入口)
n_gb_history = []
total_gb_capacity = 0
total_gb_success = 0

for sf in range(num_subframes):
    flows_data = fg.generate_flows(sf, num_subframes)
    if not flows_data:
        continue
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)

    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    # 打印 N_GB
    n_gb_values = [a.get("gb", 0) for a in action_dicts]
    if sf < 10 or sf % 50 == 0:
        print(f"  sf={sf}: N_GB per CG = {n_gb_values}, total = {sum(n_gb_values)}")

    # 运行 GB enhanced
    flows_gb = _clone_flows(flows)
    results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf, action_dicts)

    # BS 解码数
    bs_decoded = len({r.flow_id for r in results_gb if r.success})
    gb_bs_decoded += bs_decoded

    # Fig.6/7 deadline 满足数
    deadline_ok = _successful_transmission_count_within_deadline(flows_gb, results_gb, params.slot_duration_ms)
    gb_deadline_ok += deadline_ok

    # Fig.8 入口 (remaining_deadline > 0)
    from generate_paper_figures_v2 import _best_transmission_results, _fig8_tsn_flow_from_result
    best = _best_transmission_results(results_gb)
    tsun_eligible = 0
    for result in best.values():
        tsn_flow = _fig8_tsn_flow_from_result(params, result)
        if tsn_flow is not None:
            tsun_eligible += 1
    gb_tsn_eligible += tsun_eligible

    # 更新观测
    cg_stats = stats_gb.get('cg_stats', {})
    eval_total_ctus = max(1, params.total_ctus)
    eval_total_flows = max(1, len(flows))
    observations = []
    for cg_id in range(params.num_cgs):
        if cg_stats and cg_id in cg_stats:
            cg = cg_stats[cg_id]
            obs = np.array([
                cg.get('collision_ctus', 0) / eval_total_ctus,
                cg.get('idle_ctus', 0) / eval_total_ctus,
                cg.get('singleton_ctus', 0) / eval_total_ctus,
                cg.get('success_flows', 0) / eval_total_flows,
                cg.get('failed_flows', 0) / eval_total_flows
            ], dtype=np.float32)
        else:
            obs = np.zeros(5, dtype=np.float32)
        obs_history[cg_id].append(obs)
        observations.append(np.concatenate(list(obs_history[cg_id])))

    n_gb_history.append(sum(n_gb_values))

print(f"\n{'='*60}")
print(f"Heavy Poisson ({num_subframes} subframes)")
print(f"{'='*60}")
print(f"GB BS decoded:           {gb_bs_decoded}")
print(f"GB deadline_ok (Fig.6/7): {gb_deadline_ok}")
print(f"GB TSN eligible (Fig.8):  {gb_tsn_eligible}")
print(f"Ratio TSN_eligible / deadline_ok: {gb_tsn_eligible / max(1, gb_deadline_ok):.2f}")
print(f"Ratio TSN_eligible / BS_decoded:  {gb_tsn_eligible / max(1, gb_bs_decoded):.2f}")
print(f"\nN_GB total: mean={np.mean(n_gb_history):.1f}, max={max(n_gb_history)}, min={min(n_gb_history)}")
print(f"  With polling={params.gb_polling_ctus_per_reserved_slot}, ctu_density=4:")
print(f"  GB capacity per subframe ≈ {np.mean(n_gb_history) * 4:.0f} (before start_offset cap)")
