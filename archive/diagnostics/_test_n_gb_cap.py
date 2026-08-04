"""Test N_GB capping with current code (Round 19 intra-CG SIC).

The agent was trained with zero-interference GB, so it chooses N_GB=3 (max).
Test if capping N_GB at 2 or 1 brings improvement closer to paper's 24.02%.
"""
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system
from mcg_gf_noma_v3 import create_mcg_frameworks
from cmappo_v3 import CMAPPOAgent, PPOConfig
from simulation_v4 import FlowGenerator, _successful_transmission_count_within_deadline, _clone_flows
from generate_paper_figures_v2 import scenario_devices, paper_t_sub

np.random.seed(42)

def run_with_n_gb_cap(distribution, scenario, num_subframes=500, num_runs=1,
                       n_gb_cap=3, models_dir="models"):
    """Run GB-enhanced vs MCG-no-GB with N_GB capped."""
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(Path(models_dir) / f"cmappo_{scenario}_{distribution}.pt"))

    total_mcg = 0
    total_gb_enh = 0

    for run in range(num_runs):
        frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
        fg = FlowGenerator(params, channel_model, num_devices, distribution, paper_t_sub(distribution, scenario))

        history_length = 4
        obs_history = [
            deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length)
            for _ in range(params.num_cgs)
        ]
        observations = []
        for cg_id in range(params.num_cgs):
            obs_history[cg_id].append(np.zeros(5, dtype=np.float32))
            observations.append(np.concatenate(list(obs_history[cg_id])))

        for sf in range(num_subframes):
            flows_data = fg.generate_flows(sf, num_subframes)
            if not flows_data:
                continue
            devices, flows = zip(*flows_data)
            devices = list(devices)
            flows = list(flows)

            actions, _, _ = agent.select_actions(observations, deterministic=True)
            action_dicts = agent.decode_actions(actions)

            # Cap N_GB if requested
            if n_gb_cap < 3:
                action_dicts = [{**a, "gb": min(a['gb'], n_gb_cap)} for a in action_dicts]

            # MCG-no-GB (zero GB)
            gb_zero_actions = [{**a, "gb": 0} for a in action_dicts]
            flows_copy_mcg = _clone_flows(flows)
            tx_results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(
                devices, flows_copy_mcg, sf, gb_zero_actions)
            mcg_final = _successful_transmission_count_within_deadline(
                flows_copy_mcg, tx_results_mcg, params.slot_duration_ms)
            total_mcg += mcg_final

            # GB-enhanced (with capped N_GB, current Round 19 SIC)
            flows_copy_gb = _clone_flows(flows)
            tx_results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                devices, flows_copy_gb, sf, action_dicts)
            gb_final = _successful_transmission_count_within_deadline(
                flows_copy_gb, tx_results_gb, params.slot_duration_ms)
            total_gb_enh += gb_final

            # Update observations
            eval_total_ctus = max(1, params.total_ctus)
            eval_total_flows = max(1, len(flows))
            cg_stats = stats_gb.get('cg_stats', {})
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

    improvement = (total_gb_enh - total_mcg) / total_mcg * 100 if total_mcg > 0 else 0
    return {'mcg': total_mcg, 'gb_enh': total_gb_enh, 'improvement': improvement}


print("=" * 80)
print("N_GB Cap Test (Heavy Poisson, current Round 19 SIC)")
print("Paper target: up to 24.02%")
print("=" * 80)

results = {}
for cap in [3, 2, 1, 0]:
    print(f"\n--- N_GB cap={cap} ---")
    np.random.seed(42)
    r = run_with_n_gb_cap("poisson", "heavy", num_subframes=500, num_runs=1, n_gb_cap=cap)
    results[cap] = r
    print(f"  MCG={r['mcg']}, GB-enhanced={r['gb_enh']}, Improvement={r['improvement']:+.1f}%")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"{'N_GB cap':<15} | {'Improv%':>8}")
print("-" * 30)
for cap, r in results.items():
    print(f"{'N_GB=' + str(cap):<15} | {r['improvement']:>+8.1f}%")
print(f"\nPaper target: up to +24.02%")
