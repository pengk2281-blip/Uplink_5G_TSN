"""验证假设: MCG 和 GB 使用不同 channel 实现导致 GB 贡献虚高.
通过在每次调用前重置相同的 numpy seed, 确保 MCG 和 GB 看到相同的 channel.
"""
import numpy as np
import copy
from collections import deque
from system_model_v3 import create_system
from mcg_gf_noma_v3 import create_mcg_frameworks
from simulation_v4 import FlowGenerator, _clone_flows, _successful_transmission_count
from cmappo_v3 import CMAPPOAgent, PPOConfig

np.random.seed(42)

NUM_SUBFRAMES = 200

print("=" * 70)
print("Channel Control Test: Same channel for MCG vs GB")
print("=" * 70)

for scenario, dist in [("heavy", "poisson"), ("heavy", "beta")]:
    print(f"\n{'=' * 60}")
    print(f"Scenario: {scenario} {dist}")
    print(f"{'=' * 60}")

    num_devices = 50000 if scenario == "heavy" else 10000
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(f"models/cmappo_{scenario}_{dist}.pt")

    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
    fg = FlowGenerator(params, channel_model, num_devices, dist, 1000)

    history_length = 4
    obs_history = [deque([np.zeros(5, dtype=np.float32)] * history_length,
                          maxlen=history_length) for _ in range(params.num_cgs)]
    zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
    observations = []
    for cg_id in range(params.num_cgs):
        obs_history[cg_id].append(zero_obs[cg_id])
        observations.append(np.concatenate(list(obs_history[cg_id])))

    # Test 1: UNCONTROLLED (current behavior - different channels)
    mcg_unctrl = 0
    gb_unctrl = 0
    # Test 2: CONTROLLED (same channel via seed reset)
    mcg_ctrl = 0
    gb_ctrl = 0
    # Track per-subframe for detailed analysis
    unctrl_diffs = []
    ctrl_diffs = []

    for sf in range(NUM_SUBFRAMES):
        flows_data = fg.generate_flows(sf, NUM_SUBFRAMES)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows = list(flows)

        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        # === UNCONTROLLED: MCG and GB with independent channels ===
        flows_mcg = _clone_flows(flows)
        results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf, action_dicts)
        mcg_unctrl_sf = _successful_transmission_count(results_mcg)

        flows_gb = _clone_flows(flows)
        results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf, action_dicts)
        gb_unctrl_sf = _successful_transmission_count(results_gb)

        mcg_unctrl += mcg_unctrl_sf
        gb_unctrl += gb_unctrl_sf
        unctrl_diffs.append(gb_unctrl_sf - mcg_unctrl_sf)

        # === CONTROLLED: Reset seed before each call to use same channel ===
        # Save state before MCG
        seed = 12345 + sf  # deterministic per subframe
        np.random.seed(seed)
        flows_mcg2 = _clone_flows(flows)
        results_mcg2, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg2, sf, action_dicts)
        mcg_ctrl_sf = _successful_transmission_count(results_mcg2)

        # Reset to same seed for GB
        np.random.seed(seed)
        flows_gb2 = _clone_flows(flows)
        results_gb2, stats_gb2 = frameworks['gb_enhanced'].process_subframe(devices, flows_gb2, sf, action_dicts)
        gb_ctrl_sf = _successful_transmission_count(results_gb2)

        mcg_ctrl += mcg_ctrl_sf
        gb_ctrl += gb_ctrl_sf
        ctrl_diffs.append(gb_ctrl_sf - mcg_ctrl_sf)

        # Update observations (use uncontrolled GB stats, same as production)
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

    # Results
    print(f"\n--- UNCONTROLLED (different channels, current behavior) ---")
    print(f"  MCG: {mcg_unctrl} ({mcg_unctrl/NUM_SUBFRAMES:.2f}/sf)")
    print(f"  GB:  {gb_unctrl} ({gb_unctrl/NUM_SUBFRAMES:.2f}/sf)")
    print(f"  GB contribution: {gb_unctrl-mcg_unctrl} ({(gb_unctrl-mcg_unctrl)/NUM_SUBFRAMES:.2f}/sf)")
    imp_unctrl = (gb_unctrl-mcg_unctrl)/max(1,mcg_unctrl)*100
    print(f"  Improvement: +{imp_unctrl:.1f}%")
    print(f"  Negative diffs (GB < MCG): {sum(1 for d in unctrl_diffs if d < 0)}/{len(unctrl_diffs)}")
    print(f"  Max diff: {max(unctrl_diffs)}, Min diff: {min(unctrl_diffs)}")

    print(f"\n--- CONTROLLED (same channel via seed reset) ---")
    print(f"  MCG: {mcg_ctrl} ({mcg_ctrl/NUM_SUBFRAMES:.2f}/sf)")
    print(f"  GB:  {gb_ctrl} ({gb_ctrl/NUM_SUBFRAMES:.2f}/sf)")
    print(f"  GB contribution: {gb_ctrl-mcg_ctrl} ({(gb_ctrl-mcg_ctrl)/NUM_SUBFRAMES:.2f}/sf)")
    imp_ctrl = (gb_ctrl-mcg_ctrl)/max(1,mcg_ctrl)*100
    print(f"  Improvement: +{imp_ctrl:.1f}%")
    print(f"  Negative diffs (GB < MCG): {sum(1 for d in ctrl_diffs if d < 0)}/{len(ctrl_diffs)}")
    print(f"  Max diff: {max(ctrl_diffs)}, Min diff: {min(ctrl_diffs)}")

    print(f"\n--- Comparison ---")
    print(f"  Uncontrolled improvement: +{imp_unctrl:.1f}%")
    print(f"  Controlled improvement:   +{imp_ctrl:.1f}%")
    print(f"  Channel randomness inflation: {imp_unctrl - imp_ctrl:.1f}pp")
