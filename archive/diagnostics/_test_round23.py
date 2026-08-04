"""测试 Round 23 (polling=1.0 + SIC) 的 Fig.6/7 和 Fig.8 结果."""
import numpy as np
import copy
from system_model_v3 import create_system, Flow
from mcg_gf_noma_v3 import create_mcg_frameworks
from simulation_v4 import FlowGenerator, _clone_flows, _successful_transmission_count, _successful_transmission_count_within_deadline
from cmappo_v3 import CMAPPOAgent, PPOConfig
from collections import deque

np.random.seed(42)

print("="*70)
print("Round 23 Test: polling=1.0 + SIC GB decoding")
print("="*70)

# 验证参数
params, _, _, _ = create_system()
print(f"gb_polling_ctus_per_reserved_slot = {params.gb_polling_ctus_per_reserved_slot}")
print(f"ctu_allocation_mode = {params.ctu_allocation_mode}")

for scenario, dist in [("heavy", "beta"), ("heavy", "poisson"), ("light", "beta"), ("light", "poisson")]:
    print(f"\n{'='*60}")
    print(f"Scenario: {scenario} {dist}")
    print(f"{'='*60}")

    num_subframes = 500
    num_devices = 50000 if scenario == "heavy" else 10000

    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(f"models/cmappo_{scenario}_{dist}.pt")

    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
    fg = FlowGenerator(params, channel_model, num_devices, dist, 1000)

    history_length = 4
    obs_history = [deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length) for _ in range(params.num_cgs)]
    zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
    observations = []
    for cg_id in range(params.num_cgs):
        obs_history[cg_id].append(zero_obs[cg_id])
        observations.append(np.concatenate(list(obs_history[cg_id])))

    mcg_bs = 0
    mcg_dl = 0
    gb_bs = 0
    gb_dl = 0
    gb_only_bs = 0
    gb_only_dl = 0

    for sf in range(num_subframes):
        flows_data = fg.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows = list(flows)

        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        # MCG baseline
        flows_mcg = _clone_flows(flows)
        results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf)
        mcg_bs += _successful_transmission_count(results_mcg)
        mcg_dl += _successful_transmission_count_within_deadline(flows_mcg, results_mcg, params.slot_duration_ms)

        # GB enhanced
        flows_gb = _clone_flows(flows)
        results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf, action_dicts)
        gb_bs += _successful_transmission_count(results_gb)
        gb_dl += _successful_transmission_count_within_deadline(flows_gb, results_gb, params.slot_duration_ms)

        gb_only_bs += max(0, gb_bs - mcg_bs - (gb_only_bs))  # incremental
        gb_only_dl += max(0, gb_dl - mcg_dl - (gb_only_dl))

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

    # 计算改善率
    imp_bs = (gb_bs - mcg_bs) / max(1, mcg_bs) * 100
    imp_dl = (gb_dl - mcg_dl) / max(1, mcg_dl) * 100

    print(f"  MCG baseline (bs_decoded):     {mcg_bs} ({mcg_bs/num_subframes:.1f}/sf)")
    print(f"  GB enhanced (bs_decoded):      {gb_bs} ({gb_bs/num_subframes:.1f}/sf)")
    print(f"  GB contribution (bs_decoded):  {gb_bs-mcg_bs} ({(gb_bs-mcg_bs)/num_subframes:.1f}/sf)")
    print(f"  Improvement (bs_decoded):      +{imp_bs:.1f}%  [Fig.6/7 metric]")
    print(f"  MCG baseline (deadline):       {mcg_dl} ({mcg_dl/num_subframes:.1f}/sf)")
    print(f"  GB enhanced (deadline):        {gb_dl} ({gb_dl/num_subframes:.1f}/sf)")
    print(f"  GB contribution (deadline):    {gb_dl-mcg_dl} ({(gb_dl-mcg_dl)/num_subframes:.1f}/sf)")
    print(f"  Improvement (deadline):        +{imp_dl:.1f}%  [Fig.8 metric]")

# 论文目标
print(f"\n{'='*60}")
print("Paper targets:")
print("  Fig.6/7 Heavy Beta peak:   +100% vs MCG")
print("  Fig.6/7 Heavy Poisson:     +40.13% vs MCG")
print("  Fig.6/7 Light Beta peak:   +13.71% vs MCG")
print("  Fig.6/7 Light Poisson:     +8.68% vs MCG")
print("  Fig.8:                     up to +24.02% vs MCG")
