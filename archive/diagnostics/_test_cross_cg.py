"""Test cross-CG GB interference — all GB flows across all CGs share RBs.

Current fix: intra-CG interference only (3 flows per CG, each CG independent)
This test: cross-CG interference (all 12 GB flows share 4 RBs, ~3 per RB)

Also test: N_GB cap at 2 (simulating less aggressive agent)
"""
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system
from mcg_gf_noma_v3 import (
    create_mcg_frameworks, GBEnhancedMCGGFNOMA,
    _reserved_ctu_capacity, _gb_result_latency_slots, TransmissionResult,
)
from cmappo_v3 import CMAPPOAgent, PPOConfig
from simulation_v4 import FlowGenerator, _successful_transmission_count_within_deadline, _clone_flows
from generate_paper_figures_v2 import scenario_devices, paper_t_sub

np.random.seed(42)

def run_with_cross_cg_interference(distribution, scenario, num_subframes=500, num_runs=1,
                                     n_gb_cap=3, models_dir="models"):
    """Run GB-enhanced with cross-CG SIC interference.

    Collects ALL GB flows across all CGs, then applies SIC across all of them
    (simulating all GB CTUs sharing the same RB pool).
    """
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
    total_gb_succ = 0
    total_gb_att = 0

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

            # GB-enhanced — BUT we need to intercept the GB processing
            # to apply cross-CG SIC. We'll monkey-patch the framework's
            # _process_gb_retransmission_shared to collect flows and process
            # them globally.
            gb_flows_collector = []
            original_process_gb = frameworks['gb_enhanced']._process_gb_retransmission_shared

            def collect_gb(self, eligible_pairs, current_subframe, total_reserved_slots, cg_config=None):
                """Collect GB flows instead of processing them per-CG."""
                cg_ctu_count = (cg_config or {}).get('ctu_count', 0)
                cg_mcg_slots = (cg_config or {}).get('mcg_ctu_slots', 1)
                total_slot_count = (cg_config or {}).get('total_slot_count', 0)
                gb_capacity = _reserved_ctu_capacity(
                    self.params, total_reserved_slots, cg_ctu_count, cg_mcg_slots,
                    total_slot_count
                )
                batch = eligible_pairs[:gb_capacity]
                for device, flow in batch:
                    channel_gain = self.channel_model.generate_channel_gain(1)[0]
                    received_power = self.channel_model.calculate_received_power(
                        self.params.transmit_power_mw,
                        device.path_loss_linear,
                        channel_gain
                    )
                    gb_flows_collector.append((received_power, device, flow, total_reserved_slots))
                # Return empty — we'll process globally after all CGs
                failed = list(eligible_pairs[gb_capacity:])
                return [], [], failed

            # Monkey-patch
            frameworks['gb_enhanced']._process_gb_retransmission_shared = \
                lambda *a, **kw: collect_gb(frameworks['gb_enhanced'], *a, **kw)

            flows_copy_gb = _clone_flows(flows)
            tx_results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                devices, flows_copy_gb, sf, action_dicts)

            # Now process ALL collected GB flows with cross-CG SIC
            total_gb_att += len(gb_flows_collector)
            if gb_flows_collector:
                # Sort by received power descending
                gb_flows_collector.sort(key=lambda x: x[0], reverse=True)
                decoded_ids = set()
                gb_success_count = 0

                for received_power, device, flow, n_gb in gb_flows_collector:
                    # Interference from ALL other undecoded GB flows (cross-CG)
                    interference_powers = [
                        p for (p, _, f, _) in gb_flows_collector
                        if f.flow_id != flow.flow_id and f.flow_id not in decoded_ids
                    ]

                    sinr = channel_model.calculate_sinr(
                        signal_power=received_power,
                        interference_powers=interference_powers,
                        noise_power=params.noise_power_mw
                    )

                    if sinr >= params.sinr_threshold_linear:
                        latency = _gb_result_latency_slots(params, flow, 1)
                        result = TransmissionResult(
                            flow_id=flow.flow_id,
                            device_id=device.device_id,
                            success=True,
                            latency_slots=latency,
                            stage="gb",
                            sinr=sinr,
                            cg_id=flow.assigned_cg,
                            repetition=1,
                            deadline_satisfied=False,
                            flow_snapshot=flow
                        )
                        tx_results_gb.append(result)
                        flow.is_received_at_bs = True
                        flow.gb_success_repetition = 1
                        decoded_ids.add(flow.flow_id)
                        gb_success_count += 1

                total_gb_succ += gb_success_count

            # Restore original method
            frameworks['gb_enhanced']._process_gb_retransmission_shared = original_process_gb

            # Count final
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
    gb_rate = total_gb_succ / total_gb_att * 100 if total_gb_att > 0 else 0
    return {
        'mcg': total_mcg, 'gb_enh': total_gb_enh, 'improvement': improvement,
        'gb_att': total_gb_att, 'gb_succ': total_gb_succ, 'gb_rate': gb_rate
    }


print("=" * 90)
print("Cross-CG GB Interference Test (Heavy Poisson)")
print("Paper target: up to 24.02%")
print("=" * 90)

# Test 1: Cross-CG SIC, N_GB=3 (current agent max)
print("\n--- Test 1: Cross-CG SIC, N_GB cap=3 ---")
np.random.seed(42)
r1 = run_with_cross_cg_interference("poisson", "heavy", num_subframes=500, num_runs=1, n_gb_cap=3)
print(f"  MCG={r1['mcg']}, GB-enhanced={r1['gb_enh']}, Improvement={r1['improvement']:+.1f}%")
print(f"  GB attempted={r1['gb_att']}, GB success={r1['gb_succ']}, GB rate={r1['gb_rate']:.1f}%")

# Test 2: Cross-CG SIC, N_GB=2 (less aggressive)
print("\n--- Test 2: Cross-CG SIC, N_GB cap=2 ---")
np.random.seed(42)
r2 = run_with_cross_cg_interference("poisson", "heavy", num_subframes=500, num_runs=1, n_gb_cap=2)
print(f"  MCG={r2['mcg']}, GB-enhanced={r2['gb_enh']}, Improvement={r2['improvement']:+.1f}%")
print(f"  GB attempted={r2['gb_att']}, GB success={r2['gb_succ']}, GB rate={r2['gb_rate']:.1f}%")

# Test 3: Cross-CG SIC, N_GB=1 (minimal GB)
print("\n--- Test 3: Cross-CG SIC, N_GB cap=1 ---")
np.random.seed(42)
r3 = run_with_cross_cg_interference("poisson", "heavy", num_subframes=500, num_runs=1, n_gb_cap=1)
print(f"  MCG={r3['mcg']}, GB-enhanced={r3['gb_enh']}, Improvement={r3['improvement']:+.1f}%")
print(f"  GB attempted={r3['gb_att']}, GB success={r3['gb_succ']}, GB rate={r3['gb_rate']:.1f}%")

print("\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)
print(f"{'Config':<35} | {'Improv%':>8} | {'GB_succ':>8} | {'GB_rate%':>8}")
print("-" * 70)
print(f"{'Cross-CG SIC, N_GB=3 (current max)':<35} | {r1['improvement']:>+8.1f}% | {r1['gb_succ']:>8} | {r1['gb_rate']:>8.1f}%")
print(f"{'Cross-CG SIC, N_GB=2':<35} | {r2['improvement']:>+8.1f}% | {r2['gb_succ']:>8} | {r2['gb_rate']:>8.1f}%")
print(f"{'Cross-CG SIC, N_GB=1':<35} | {r3['improvement']:>+8.1f}% | {r3['gb_succ']:>8} | {r3['gb_rate']:>8.1f}%")
print(f"\nPaper target: up to 24.02%")
