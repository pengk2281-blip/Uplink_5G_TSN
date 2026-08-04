"""Test GB WITHOUT SIC (no successive interference cancellation).

Hypothesis: The paper uses polling to avoid collisions (1 flow per CTU),
but does NOT use SIC for GB. Each flow independently checks SINR against
threshold, with interference from ALL other GB flows on the same RB.

With SIC: ~100% success (strongest decodes, subtracted, next decodes)
Without SIC: ~50% success (each flow sees full interference from others)

Paper target: up to 24.02% improvement.
"""
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system
from mcg_gf_noma_v3 import (
    create_mcg_frameworks, _reserved_ctu_capacity, _gb_result_latency_slots,
    TransmissionResult,
)
from cmappo_v3 import CMAPPOAgent, PPOConfig
from simulation_v4 import FlowGenerator, _successful_transmission_count_within_deadline, _clone_flows
from generate_paper_figures_v2 import scenario_devices, paper_t_sub

np.random.seed(42)

def run_with_non_sic_gb(distribution, scenario, num_subframes=500, num_runs=1,
                          use_cross_cg=True, models_dir="models"):
    """Run GB-enhanced with NON-SIC GB decoding.

    Without SIC: each flow independently checks SINR (no subtraction).
    With cross-CG: all GB flows across CGs share RB pool.
    Without cross-CG: only intra-CG flows interfere.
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

            # MCG-no-GB
            gb_zero_actions = [{**a, "gb": 0} for a in action_dicts]
            flows_copy_mcg = _clone_flows(flows)
            tx_results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(
                devices, flows_copy_mcg, sf, gb_zero_actions)
            mcg_final = _successful_transmission_count_within_deadline(
                flows_copy_mcg, tx_results_mcg, params.slot_duration_ms)
            total_mcg += mcg_final

            # GB-enhanced with NON-SIC GB
            gb_collector = []
            original_gb = frameworks['gb_enhanced']._process_gb_retransmission_shared

            def collect_gb(self, eligible_pairs, current_subframe, total_reserved_slots, cg_config=None):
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
                    # Tag with CG for intra-CG mode
                    cg_id = (cg_config or {}).get('cg_id', 0)
                    gb_collector.append((received_power, device, flow, cg_id))
                failed = list(eligible_pairs[gb_capacity:])
                return [], [], failed

            frameworks['gb_enhanced']._process_gb_retransmission_shared = \
                lambda *a, **kw: collect_gb(frameworks['gb_enhanced'], *a, **kw)

            flows_copy_gb = _clone_flows(flows)
            tx_results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                devices, flows_copy_gb, sf, action_dicts)

            # NON-SIC GB decoding
            total_gb_att += len(gb_collector)
            if gb_collector:
                if use_cross_cg:
                    # Cross-CG: all GB flows share 1 RB
                    groups = {0: gb_collector}
                else:
                    # Intra-CG: group by CG
                    groups = {}
                    for item in gb_collector:
                        cg_id = item[3]
                        if cg_id not in groups:
                            groups[cg_id] = []
                        groups[cg_id].append(item)

                gb_success_count = 0
                for group_id, group in groups.items():
                    # NON-SIC: each flow sees interference from ALL others
                    # (no subtraction of decoded flows)
                    for received_power, device, flow, cg_id in group:
                        interference_powers = [
                            p for (p, _, f, _) in group
                            if f.flow_id != flow.flow_id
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
                            gb_success_count += 1

                total_gb_succ += gb_success_count

            frameworks['gb_enhanced']._process_gb_retransmission_shared = original_gb

            gb_final = _successful_transmission_count_within_deadline(
                flows_copy_gb, tx_results_gb, params.slot_duration_ms)
            total_gb_enh += gb_final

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
print("NON-SIC GB Decoding Test (Heavy Poisson)")
print("Hypothesis: GB does NOT use SIC → each flow sees full interference")
print("Paper target: up to 24.02%")
print("=" * 90)

# Test 1: NON-SIC, intra-CG (3 flows per CG)
print("\n--- Test 1: NON-SIC, intra-CG (3 flows/group) ---")
np.random.seed(42)
r1 = run_with_non_sic_gb("poisson", "heavy", num_subframes=500, num_runs=1, use_cross_cg=False)
print(f"  MCG={r1['mcg']}, GB-enhanced={r1['gb_enh']}, Improvement={r1['improvement']:+.1f}%")
print(f"  GB attempted={r1['gb_att']}, GB success={r1['gb_succ']}, GB rate={r1['gb_rate']:.1f}%")

# Test 2: NON-SIC, cross-CG (all 7 on 1 RB)
print("\n--- Test 2: NON-SIC, cross-CG (7 flows on 1 RB) ---")
np.random.seed(42)
r2 = run_with_non_sic_gb("poisson", "heavy", num_subframes=500, num_runs=1, use_cross_cg=True)
print(f"  MCG={r2['mcg']}, GB-enhanced={r2['gb_enh']}, Improvement={r2['improvement']:+.1f}%")
print(f"  GB attempted={r2['gb_att']}, GB success={r2['gb_succ']}, GB rate={r2['gb_rate']:.1f}%")

print("\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)
print(f"{'Config':<35} | {'Improv%':>8} | {'GB_att':>8} | {'GB_succ':>8} | {'GB_rate%':>8}")
print("-" * 80)
print(f"{'NON-SIC, intra-CG (3/group)':<35} | {r1['improvement']:>+8.1f}% | {r1['gb_att']:>8} | {r1['gb_succ']:>8} | {r1['gb_rate']:>8.1f}%")
print(f"{'NON-SIC, cross-CG (7 on 1 RB)':<35} | {r2['improvement']:>+8.1f}% | {r2['gb_att']:>8} | {r2['gb_succ']:>8} | {r2['gb_rate']:>8.1f}%")
print(f"\nPaper target: up to +24.02%")
print(f"Current SIC intra-CG: +48.5%")
