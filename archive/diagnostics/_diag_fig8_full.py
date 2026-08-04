"""Fig.8 overshoot root cause analysis — full 1000-subframe diagnostic.

Tests multiple mitigation strategies for the +47% vs paper's +24.02% overshoot.

Strategy A: Baseline (current config)
Strategy B: Reduce GB polling capacity (gb_polling_ctus_per_reserved_slot 1.0 → 0.5)
Strategy C: Reset random seed between frameworks (fix paired comparison noise)
Strategy D: Add GB SINR penalty (higher threshold for GB)
"""
import copy
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system, SystemParameters
from mcg_gf_noma_v3 import create_mcg_frameworks
from cmappo_v3 import CMAPPOAgent, PPOConfig
from simulation_v4 import FlowGenerator
# Import scenario_devices from generate_paper_figures_v2
import sys
sys.path.insert(0, str(Path(__file__).parent))
from generate_paper_figures_v2 import scenario_devices, _clone_flows, _add_fig8_tsn_arrivals, _fig8_tsn_success_count, FIG8_SCHEMES, paper_t_sub


def run_fig8_diagnostic(distribution, scenario, num_subframes=1000, num_runs=2,
                         models_dir="models", gb_polling=1.0, reset_seed=False,
                         verbose=True):
    """Run Fig.8 diagnostic with detailed GF/GB breakdown."""
    num_devices = scenario_devices(scenario)
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.gb_polling_ctus_per_reserved_slot = gb_polling

    # Load agent
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    model_path = Path(models_dir) / f"cmappo_{scenario}_{distribution}.pt"
    agent.load(str(model_path))
    if verbose:
        print(f"  Loaded model: {model_path}")

    # Tracking
    total_gf_succ_gb = 0  # GB-enhanced GF success
    total_gf_succ_mcg = 0  # MCG-no-GB GF success
    total_gb_eligible = 0
    total_gb_success = 0
    total_mcg_succ = 0
    total_gb_enh_succ = 0
    total_flows = 0
    total_gb_capacity = 0

    # Action tracking
    action_n_gb = []
    action_n_r = []
    action_n_ctu = []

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
            total_flows += len(flows)

            # Agent action
            actions, _, _ = agent.select_actions(observations, deterministic=True)
            action_dicts = agent.decode_actions(actions)

            # Track actions
            for ad in action_dicts:
                action_n_gb.append(ad['gb'])
                action_n_r.append(ad['repetition'])
                action_n_ctu.append(ad['ctu'])

            # Save random state
            rng_state = np.random.get_state()

            # Run GB-enhanced
            flows_copy_gb = _clone_flows(flows)
            tx_results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                devices, flows_copy_gb, sf, action_dicts
            )

            # Get GB stats
            cg_stats = stats_gb.get('cg_stats', {})
            gf_succ_gb = sum(cg.get('success_flows', 0) for cg in cg_stats.values())
            gf_failed = sum(cg.get('failed_flows', 0) for cg in cg_stats.values())
            gb_eligible = stats_gb.get('gb_eligible_count', 0)
            gb_success = stats_gb.get('gb_success_count', 0)
            gb_capacity = stats_gb.get('gb_capacity_total', 0)

            total_gf_succ_gb += gf_succ_gb
            total_gb_eligible += gb_eligible
            total_gb_success += gb_success
            total_gb_capacity += gb_capacity

            # Reset random state for MCG-no-GB if requested
            if reset_seed:
                np.random.set_state(rng_state)

            # Run MCG-no-GB
            gb_zero_actions = [{**a, "gb": 0} for a in action_dicts]
            flows_copy_mcg = _clone_flows(flows)
            tx_results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
                devices, flows_copy_mcg, sf, gb_zero_actions
            )

            cg_stats_mcg = stats_mcg.get('cg_stats', {})
            gf_succ_mcg = sum(cg.get('success_flows', 0) for cg in cg_stats_mcg.values())
            total_gf_succ_mcg += gf_succ_mcg

            # Update observations from gb_enhanced stats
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

            # Count final successes (GF + GB for gb_enhanced, GF only for mcg)
            # Use deadline_satisfied metric via _successful_transmission_count_within_deadline
            from simulation_v4 import _successful_transmission_count_within_deadline
            gb_final = _successful_transmission_count_within_deadline(
                flows_copy_gb, tx_results_gb, params.slot_duration_ms)
            mcg_final = _successful_transmission_count_within_deadline(
                flows_copy_mcg, tx_results_mcg, params.slot_duration_ms)
            total_gb_enh_succ += gb_final
            total_mcg_succ += mcg_final

    improvement = (total_gb_enh_succ - total_mcg_succ) / total_mcg_succ * 100 if total_mcg_succ > 0 else 0

    return {
        'total_flows': total_flows,
        'gf_succ_gb': total_gf_succ_gb,
        'gf_succ_mcg': total_gf_succ_mcg,
        'gb_eligible': total_gb_eligible,
        'gb_success': total_gb_success,
        'gb_capacity': total_gb_capacity,
        'mcg_succ': total_mcg_succ,
        'gb_enh_succ': total_gb_enh_succ,
        'improvement': improvement,
        'avg_n_gb': np.mean(action_n_gb) if action_n_gb else 0,
        'avg_n_r': np.mean(action_n_r) if action_n_r else 0,
        'avg_n_ctu': np.mean(action_n_ctu) if action_n_ctu else 0,
    }


print("=" * 100)
print("Fig.8 Overshoot Root Cause Analysis — Heavy Poisson (the +47% scenario)")
print("Paper target: 'up to 24.02%' (Poisson-emphasized)")
print("=" * 100)

# Strategy A: Baseline
print("\n--- Strategy A: Baseline (gb_polling=1.0, no seed reset) ---")
np.random.seed(42)
result_a = run_fig8_diagnostic("poisson", "heavy", num_subframes=1000, num_runs=2,
                                 gb_polling=1.0, reset_seed=False)
print(f"  Flows: {result_a['total_flows']}")
print(f"  GF success: GB-enhanced={result_a['gf_succ_gb']}, MCG-no-GB={result_a['gf_succ_mcg']}")
print(f"  GB eligible: {result_a['gb_eligible']}, GB success: {result_a['gb_success']}, GB capacity: {result_a['gb_capacity']}")
print(f"  Final: MCG={result_a['mcg_succ']}, GB-enhanced={result_a['gb_enh_succ']}")
print(f"  Improvement: {result_a['improvement']:+.1f}%")
print(f"  Avg actions: N_CTU={result_a['avg_n_ctu']:.1f}, N_r={result_a['avg_n_r']:.1f}, N_GB={result_a['avg_n_gb']:.1f}")

# Strategy B: Reset seed between frameworks
print("\n--- Strategy B: Reset seed between frameworks (fix paired noise) ---")
np.random.seed(42)
result_b = run_fig8_diagnostic("poisson", "heavy", num_subframes=1000, num_runs=2,
                                 gb_polling=1.0, reset_seed=True)
print(f"  Flows: {result_b['total_flows']}")
print(f"  GF success: GB-enhanced={result_b['gf_succ_gb']}, MCG-no-GB={result_b['gf_succ_mcg']}")
print(f"  GB eligible: {result_b['gb_eligible']}, GB success: {result_b['gb_success']}, GB capacity: {result_b['gb_capacity']}")
print(f"  Final: MCG={result_b['mcg_succ']}, GB-enhanced={result_b['gb_enh_succ']}")
print(f"  Improvement: {result_b['improvement']:+.1f}%")

# Strategy C: Reduce GB polling capacity
print("\n--- Strategy C: Reduce GB polling capacity (1.0 → 0.5) ---")
np.random.seed(42)
result_c = run_fig8_diagnostic("poisson", "heavy", num_subframes=1000, num_runs=2,
                                 gb_polling=0.5, reset_seed=False)
print(f"  Flows: {result_c['total_flows']}")
print(f"  GF success: GB-enhanced={result_c['gf_succ_gb']}, MCG-no-GB={result_c['gf_succ_mcg']}")
print(f"  GB eligible: {result_c['gb_eligible']}, GB success: {result_c['gb_success']}, GB capacity: {result_c['gb_capacity']}")
print(f"  Final: MCG={result_c['mcg_succ']}, GB-enhanced={result_c['gb_enh_succ']}")
print(f"  Improvement: {result_c['improvement']:+.1f}%")

# Strategy D: Reset seed + reduced polling
print("\n--- Strategy D: Reset seed + reduced polling (0.5) ---")
np.random.seed(42)
result_d = run_fig8_diagnostic("poisson", "heavy", num_subframes=1000, num_runs=2,
                                 gb_polling=0.5, reset_seed=True)
print(f"  Flows: {result_d['total_flows']}")
print(f"  GF success: GB-enhanced={result_d['gf_succ_gb']}, MCG-no-GB={result_d['gf_succ_mcg']}")
print(f"  GB eligible: {result_d['gb_eligible']}, GB success: {result_d['gb_success']}, GB capacity: {result_d['gb_capacity']}")
print(f"  Final: MCG={result_d['mcg_succ']}, GB-enhanced={result_d['gb_enh_succ']}")
print(f"  Improvement: {result_d['improvement']:+.1f}%")

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)
print(f"{'Strategy':<50} | {'Improv%':>8} | {'GB_succ':>8} | {'GF_noise':>10}")
print("-" * 85)
print(f"{'A: Baseline (polling=1.0, no reset)':<50} | {result_a['improvement']:>+8.1f}% | {result_a['gb_success']:>8} | {result_a['gf_succ_gb']-result_a['gf_succ_mcg']:>+10}")
print(f"{'B: Reset seed (polling=1.0)':<50} | {result_b['improvement']:>+8.1f}% | {result_b['gb_success']:>8} | {result_b['gf_succ_gb']-result_b['gf_succ_mcg']:>+10}")
print(f"{'C: Reduced polling (0.5, no reset)':<50} | {result_c['improvement']:>+8.1f}% | {result_c['gb_success']:>8} | {result_c['gf_succ_gb']-result_c['gf_succ_mcg']:>+10}")
print(f"{'D: Reset seed + reduced polling (0.5)':<50} | {result_d['improvement']:>+8.1f}% | {result_d['gb_success']:>8} | {result_d['gf_succ_gb']-result_d['gf_succ_mcg']:>+10}")
print(f"\nPaper target: up to 24.02%")
