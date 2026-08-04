"""诊断 Fig.6/7 MCG 基线和 GB 贡献, 理解 Heavy Beta vs Heavy Poisson 差异."""
import numpy as np
import copy
from system_model_v3 import create_system, Flow
from mcg_gf_noma_v3 import create_mcg_frameworks, MCGGFNOMANoGB
from simulation_v4 import FlowGenerator, _clone_flows, _successful_transmission_count_within_deadline
from cmappo_v3 import CMAPPOAgent, PPOConfig
from collections import deque

np.random.seed(42)

# 测试两个场景
for scenario, dist in [("heavy", "beta"), ("heavy", "poisson")]:
    print(f"\n{'='*60}")
    print(f"Scenario: {scenario} {dist}")
    print(f"{'='*60}")

    num_subframes = 200
    num_devices = 50000 if scenario == "heavy" else 10000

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
    mcg_total = 0
    gb_total = 0
    gb_enhanced_total = 0
    total_arrivals = 0

    for sf in range(num_subframes):
        flows_data = fg.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows = list(flows)
        total_arrivals += len(flows)

        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        # MCG baseline (no GB)
        flows_mcg = _clone_flows(flows)
        results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
        mcg_success = _successful_transmission_count_within_deadline(flows_mcg, results_mcg, params.slot_duration_ms)
        mcg_total += mcg_success

        # GB enhanced
        flows_gb = _clone_flows(flows)
        results_gb, _ = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf, action_dicts)
        gb_success = _successful_transmission_count_within_deadline(flows_gb, results_gb, params.slot_duration_ms)
        gb_enhanced_total += gb_success

        # GB-only contribution
        gb_only = gb_success - mcg_success
        gb_total += max(0, gb_only)

        # 更新观测
        cg_stats = _.get('cg_stats', {}) if isinstance(_, dict) else {}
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

    print(f"Total arrivals:          {total_arrivals} ({total_arrivals/num_subframes:.1f}/sf)")
    print(f"MCG baseline (deadline): {mcg_total} ({mcg_total/num_subframes:.1f}/sf)")
    print(f"GB enhanced (deadline):  {gb_enhanced_total} ({gb_enhanced_total/num_subframes:.1f}/sf)")
    print(f"GB-only contribution:    {gb_total} ({gb_total/num_subframes:.1f}/sf)")
    print(f"Improvement vs MCG:      +{gb_total/max(1,mcg_total)*100:.1f}%")
    print(f"GB success / capacity:   {gb_total/max(1,gb_total):.1%} (capacity ≈ 24 with polling=16)")
