"""Diagnostic: find exact discrepancy between 5G-side deadline_satisfied
and Fig.8 TSN success count for Heavy Poisson.

Hypothesis: Fig.8 counts MORE flows than 5G-side. Find which flows are extra.
"""
import numpy as np
import copy
from collections import deque
from system_model_v3 import create_system, Flow
from mcg_gf_noma_v3 import create_mcg_frameworks
from simulation_v4 import (
    FlowGenerator, _clone_flows,
    _successful_transmission_count,
    _successful_transmission_count_within_deadline,
    _successful_flow_results_within_deadline,
)
from cmappo_v3 import CMAPPOAgent, PPOConfig
from generate_paper_figures_v2 import (
    _best_transmission_results, _fig8_tsn_flow_from_result,
    _add_fig8_tsn_arrivals, _fig8_tsn_success_count,
)

np.random.seed(42)

NUM_SUBFRAMES = 50
SCENARIO = "heavy"
DIST = "poisson"

print(f"Diagnostic: 5G-side vs Fig.8 discrepancy ({SCENARIO} {DIST}, {NUM_SUBFRAMES} sf)")
print("=" * 70)

params, channel_model, frame_structure, sic_decoder = create_system()
params.cmappo_action_projection_mode = "paper_dynamic_repetition"

agent = CMAPPOAgent(PPOConfig())
agent.load(f"models/cmappo_{SCENARIO}_{DIST}.pt")

frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
num_devices = 50000 if SCENARIO == "heavy" else 10000
fg = FlowGenerator(params, channel_model, num_devices, DIST, 1000)

history_length = 4
obs_history = [deque([np.zeros(5, dtype=np.float32)] * history_length,
                      maxlen=history_length) for _ in range(params.num_cgs)]
zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
observations = []
for cg_id in range(params.num_cgs):
    obs_history[cg_id].append(zero_obs[cg_id])
    observations.append(np.concatenate(list(obs_history[cg_id])))

# Track per-flow details
mcg_5gside_flows = set()  # flow_ids counted by 5G-side deadline_satisfied
gb_5gside_flows = set()
mcg_fig8_arrival_flows = set()  # flow_ids that entered Fig.8 TSN
gb_fig8_arrival_flows = set()

# Also track per-flow latency and deadline check details
flow_details = {}  # flow_id -> {latency, hop, deadline, 5gside_pass, fig8_arrive, fig8_pass}

for sf in range(NUM_SUBFRAMES):
    flows_data = fg.generate_flows(sf, NUM_SUBFRAMES)
    if not flows_data:
        continue
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)

    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    # === MCG (with channel control: save state before MCG) ===
    rng_state_for_gb = np.random.get_state()
    flows_mcg = _clone_flows(flows)
    results_mcg, _ = frameworks['mcg_no_gb'].process_subframe(devices, flows_mcg, sf, action_dicts)

    # 5G-side deadline_satisfied for MCG
    mcg_ok_results = _successful_flow_results_within_deadline(
        flows_mcg, results_mcg, params.slot_duration_ms
    )
    for flow, result in mcg_ok_results:
        mcg_5gside_flows.add(flow.flow_id)
        flow_details.setdefault(flow.flow_id, {})["mcg_5gside_pass"] = True
        flow_details[flow.flow_id].update({
            "latency": result.latency_slots, "hop": int(flow.hop_count or 1),
            "deadline": flow.deadline, "flow_type": flow.flow_type.value
        })

    # Orphan GB for MCG (shouldn't exist since MCG has N_GB=0)
    current_ids = {f.flow_id for f in flows_mcg}
    for result in results_mcg:
        if result.success and result.flow_id not in current_ids:
            snap = result.flow_snapshot
            if snap:
                tsn_delay = int(snap.hop_count or 1)
                if (result.latency_slots + tsn_delay) * params.slot_duration_ms <= snap.deadline:
                    mcg_5gside_flows.add(result.flow_id)
                    flow_details.setdefault(result.flow_id, {})["mcg_5gside_pass"] = True

    # Fig.8 arrivals for MCG
    best_mcg = _best_transmission_results(results_mcg)
    for fid, result in best_mcg.items():
        tsn_flow = _fig8_tsn_flow_from_result(params, result)
        if tsn_flow is None:
            continue
        mcg_fig8_arrival_flows.add(fid)
        flow_details.setdefault(fid, {})["mcg_fig8_arrive"] = True
        flow_details[fid].update({
            "latency": result.latency_slots,
            "hop": int(tsn_flow.hop_count or 1),
            "deadline": result.flow_snapshot.deadline if result.flow_snapshot else 0,
        })

    # === GB enhanced (restore RNG state) ===
    np.random.set_state(rng_state_for_gb)
    flows_gb = _clone_flows(flows)
    results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(devices, flows_gb, sf, action_dicts)

    # 5G-side deadline_satisfied for GB
    gb_ok_results = _successful_flow_results_within_deadline(
        flows_gb, results_gb, params.slot_duration_ms
    )
    for flow, result in gb_ok_results:
        gb_5gside_flows.add(flow.flow_id)
        flow_details.setdefault(flow.flow_id, {})["gb_5gside_pass"] = True
        flow_details[flow.flow_id].update({
            "latency": result.latency_slots, "hop": int(flow.hop_count or 1),
            "deadline": flow.deadline, "flow_type": flow.flow_type.value
        })

    # Orphan GB flows
    current_ids_gb = {f.flow_id for f in flows_gb}
    for result in results_gb:
        if result.success and result.flow_id not in current_ids_gb:
            snap = result.flow_snapshot
            if snap:
                tsn_delay = int(snap.hop_count or 1)
                if (result.latency_slots + tsn_delay) * params.slot_duration_ms <= snap.deadline:
                    gb_5gside_flows.add(result.flow_id)
                    flow_details.setdefault(result.flow_id, {})["gb_5gside_pass"] = True
                    flow_details[result.flow_id].update({
                        "latency": result.latency_slots, "hop": tsn_delay,
                        "deadline": snap.deadline, "orphan": True
                    })

    # Fig.8 arrivals for GB
    best_gb = _best_transmission_results(results_gb)
    for fid, result in best_gb.items():
        tsn_flow = _fig8_tsn_flow_from_result(params, result)
        if tsn_flow is None:
            continue
        gb_fig8_arrival_flows.add(fid)
        flow_details.setdefault(fid, {})["gb_fig8_arrive"] = True
        flow_details[fid].update({
            "latency": result.latency_slots,
            "hop": int(tsn_flow.hop_count or 1),
            "deadline": result.flow_snapshot.deadline if result.flow_snapshot else 0,
        })

    # Update observations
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

print(f"\n--- Counts ---")
print(f"  MCG 5G-side deadline_satisfied: {len(mcg_5gside_flows)}")
print(f"  MCG Fig.8 arrivals:             {len(mcg_fig8_arrival_flows)}")
print(f"  GB  5G-side deadline_satisfied: {len(gb_5gside_flows)}")
print(f"  GB  Fig.8 arrivals:             {len(gb_fig8_arrival_flows)}")

print(f"\n--- Set Differences ---")
mcg_only_5gside = mcg_5gside_flows - mcg_fig8_arrival_flows
mcg_only_fig8 = mcg_fig8_arrival_flows - mcg_5gside_flows
print(f"  MCG: in 5G-side but NOT Fig.8: {len(mcg_only_5gside)}")
print(f"  MCG: in Fig.8 but NOT 5G-side: {len(mcg_only_fig8)}")

gb_only_5gside = gb_5gside_flows - gb_fig8_arrival_flows
gb_only_fig8 = gb_fig8_arrival_flows - gb_5gside_flows
print(f"  GB:  in 5G-side but NOT Fig.8: {len(gb_only_5gside)}")
print(f"  GB:  in Fig.8 but NOT 5G-side: {len(gb_only_fig8)}")

# Analyze the discrepancy: flows in Fig.8 but NOT 5G-side
print(f"\n--- Discrepancy Analysis (Fig.8 arrivals but NOT 5G-side) ---")
print(f"\nGB flows in Fig.8 but NOT 5G-side ({len(gb_only_fig8)} flows):")
if gb_only_fig8:
    # Sample some
    sample_ids = list(gb_only_fig8)[:20]
    print(f"  {'flow_id':<10} {'latency':<10} {'hop':<6} {'deadline':<10} {'(lat+hop)*0.125':<18} {'pass?':<8} {'orphan':<8}")
    for fid in sample_ids:
        d = flow_details.get(fid, {})
        lat = d.get("latency", "?")
        hop = d.get("hop", "?")
        dl = d.get("deadline", "?")
        orphan = d.get("orphan", False)
        if isinstance(lat, (int, float)) and isinstance(hop, (int, float)) and isinstance(dl, (int, float)):
            total = (lat + hop) * 0.125
            pass_check = total <= dl
            print(f"  {fid:<10} {lat:<10} {hop:<6} {dl:<10.3f} {total:<18.3f} {str(pass_check):<8} {str(orphan):<8}")
        else:
            print(f"  {fid:<10} {lat!s:<10} {hop!s:<6} {dl!s:<10}")

print(f"\nMCG flows in Fig.8 but NOT 5G-side ({len(mcg_only_fig8)} flows):")
if mcg_only_fig8:
    sample_ids = list(mcg_only_fig8)[:20]
    print(f"  {'flow_id':<10} {'latency':<10} {'hop':<6} {'deadline':<10} {'(lat+hop)*0.125':<18} {'pass?':<8}")
    for fid in sample_ids:
        d = flow_details.get(fid, {})
        lat = d.get("latency", "?")
        hop = d.get("hop", "?")
        dl = d.get("deadline", "?")
        if isinstance(lat, (int, float)) and isinstance(hop, (int, float)) and isinstance(dl, (int, float)):
            total = (lat + hop) * 0.125
            pass_check = total <= dl
            print(f"  {fid:<10} {lat:<10} {hop:<6} {dl:<10.3f} {total:<18.3f} {str(pass_check):<8}")
        else:
            print(f"  {fid:<10} {lat!s:<10} {hop!s:<6} {dl!s:<10}")

# Also check flows in 5G-side but NOT Fig.8
print(f"\n--- Reverse Discrepancy (5G-side but NOT Fig.8 arrivals) ---")
print(f"\nGB flows in 5G-side but NOT Fig.8 ({len(gb_only_5gside)} flows):")
if gb_only_5gside:
    sample_ids = list(gb_only_5gside)[:10]
    for fid in sample_ids:
        d = flow_details.get(fid, {})
        print(f"  flow_id={fid}, details={d}")

# Now run the actual Fig.8 TSN simulation to get final success count
print(f"\n--- Actual Fig.8 TSN Success (via _fig8_tsn_success_count) ---")
# Rebuild arrivals properly
arrivals_mcg = [[] for _ in range(NUM_SUBFRAMES)]
arrivals_gb = [[] for _ in range(NUM_SUBFRAMES)]

# Re-run to populate arrivals (simpler than tracking)
fg.reset()
np.random.seed(42)
obs_history2 = [deque([np.zeros(5, dtype=np.float32)] * history_length,
                       maxlen=history_length) for _ in range(params.num_cgs)]
observations2 = []
for cg_id in range(params.num_cgs):
    obs_history2[cg_id].append(zero_obs[cg_id])
    observations2.append(np.concatenate(list(obs_history2[cg_id])))

frameworks2 = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
fg2 = FlowGenerator(params, channel_model, num_devices, DIST, 1000)

for sf in range(NUM_SUBFRAMES):
    flows_data = fg2.generate_flows(sf, NUM_SUBFRAMES)
    if not flows_data:
        continue
    devices2, flows2 = zip(*flows_data)
    devices2 = list(devices2)
    flows2 = list(flows2)

    actions2, _, _ = agent.select_actions(observations2, deterministic=True)
    action_dicts2 = agent.decode_actions(actions2)

    rng_state2 = np.random.get_state()
    flows_mcg2 = _clone_flows(flows2)
    results_mcg2, _ = frameworks2['mcg_no_gb'].process_subframe(devices2, flows_mcg2, sf, action_dicts2)
    _add_fig8_tsn_arrivals(arrivals_mcg, params, results_mcg2)

    np.random.set_state(rng_state2)
    flows_gb2 = _clone_flows(flows2)
    results_gb2, stats_gb2 = frameworks2['gb_enhanced'].process_subframe(devices2, flows_gb2, sf, action_dicts2)
    _add_fig8_tsn_arrivals(arrivals_gb, params, results_gb2)

    cg_stats = stats_gb2.get('cg_stats', {})
    eval_total_ctus = max(1, params.total_ctus)
    eval_total_flows = max(1, len(flows2))
    observations2 = []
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
        obs_history2[cg_id].append(obs)
        observations2.append(np.concatenate(list(obs_history2[cg_id])))

mcg_arrival_count = sum(len(b) for b in arrivals_mcg)
gb_arrival_count = sum(len(b) for b in arrivals_gb)
print(f"  MCG arrivals: {mcg_arrival_count}")
print(f"  GB  arrivals: {gb_arrival_count}")

mcg_cqf = _fig8_tsn_success_count(params, arrivals_mcg, "cqf", scenario=SCENARIO)
gb_cqf = _fig8_tsn_success_count(params, arrivals_gb, "cqf", scenario=SCENARIO)
print(f"  MCG+CQF success: {mcg_cqf:.0f}")
print(f"  GB +CQF success: {gb_cqf:.0f}")
print(f"  MCG arrivals - success: {mcg_arrival_count - mcg_cqf:.0f} (dropped by TSN deadline)")
print(f"  GB  arrivals - success: {gb_arrival_count - gb_cqf:.0f} (dropped by TSN deadline)")
