"""Diagnose the Heavy Beta Fig.6/7 gap (+23.7% vs paper +100%).

Trace per-subframe flow counts, MCG/GB success rates, GB eligibility,
and channel/collision diagnostics to identify where flows are lost.
"""
import numpy as np
from pathlib import Path
from collections import deque

from reproduction.fig67 import make_sim_from_profile
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from cmappo_v3 import CMAPPOAgent, PPOConfig
from mcg_gf_noma_v3 import create_mcg_frameworks, TransmissionResult
from simulation_v4 import _clone_flows, fig67_success_count

np.random.seed(42)

NUM_SUBFRAMES = 200
SCENARIO = "heavy"
DIST = "beta"

print("=" * 78)
print(f"Diagnostic: {SCENARIO} {DIST}, {NUM_SUBFRAMES} subframes")
print("=" * 78)

num_devices = 50000
sim = make_sim_from_profile(
    num_devices=num_devices,
    num_subframes=NUM_SUBFRAMES,
    distribution=DIST,
    scenario=SCENARIO,
    t_sub=1000,
    fig67_assumption_profile=DEFAULT_FIG67_ASSUMPTION_PROFILE,
)
sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

model_path = Path(f"models/cmappo_{SCENARIO}_{DIST}.pt")
agent = CMAPPOAgent(PPOConfig())
agent.load(str(model_path))

# Replicate run_5g_side_comparison_with_agent inner loop with diagnostics
sim.flow_generator.reset()
frameworks = create_mcg_frameworks(
    sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder
)

history_length = 4
obs_history = [
    deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length)
    for _ in range(sim.params.num_cgs)
]
zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(sim.params.num_cgs)]
observations = []
for cg_id in range(sim.params.num_cgs):
    obs_history[cg_id].append(zero_obs[cg_id])
    observations.append(np.concatenate(list(obs_history[cg_id])))

arrival_counts = []
mcg_gf_success = []
gb_gf_success = []
gb_gb_success = []
mcg_ds_counts = []
gb_ds_counts = []
gb_eligible_counts = []
gb_attempted_counts = []
collision_ctus_counts = []
singleton_ctus_counts = []
total_ctus_seen = []

for subframe in range(NUM_SUBFRAMES):
    flows_data = sim.flow_generator.generate_flows(subframe, NUM_SUBFRAMES)
    arrival_counts.append(len(flows_data))

    if not flows_data:
        mcg_gf_success.append(0)
        gb_gf_success.append(0)
        gb_gb_success.append(0)
        mcg_ds_counts.append(0)
        gb_ds_counts.append(0)
        continue

    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows_list = list(flows)

    # CMA-PPO action
    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    # Channel control: save RNG state before GB
    rng_state_before_gb = np.random.get_state()

    # GB-enhanced path
    flows_gb = _clone_flows(flows_list)
    for f in flows_gb:
        sim.tsn_network.calculate_path(f)
    results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
        devices, flows_gb, subframe, action_dicts
    )

    # Count GB stages
    gf_in_gb = sum(1 for r in results_gb if r.success and r.stage == "gf")
    gb_in_gb = sum(1 for r in results_gb if r.success and r.stage == "gb")
    gb_gf_success.append(gf_in_gb)
    gb_gb_success.append(gb_in_gb)

    # GB eligibility diagnostic
    gb_eligible = stats_gb.get('gb_eligible_flows', 0)
    gb_attempted = stats_gb.get('gb_attempted', 0)
    gb_eligible_counts.append(gb_eligible)
    gb_attempted_counts.append(gb_attempted)

    # Update observations (using GB stats as in production path)
    cg_stats = stats_gb.get('cg_stats', {})
    eval_total_ctus = max(1, sim.params.total_ctus)
    eval_total_flows = max(1, len([f for f in flows if f.assigned_cg >= 0]) if flows else 1)
    observations = []
    for cg_id in range(sim.params.num_cgs):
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

    # Deadline-satisfied count for GB-enhanced
    gb_ds = fig67_success_count(
        flows_gb, results_gb, sim.params.slot_duration_ms, "deadline_satisfied"
    )
    gb_ds_counts.append(gb_ds)

    # MCG-no-GB path
    np.random.set_state(rng_state_before_gb)
    flows_mcg = _clone_flows(flows_list)
    for f in flows_mcg:
        sim.tsn_network.calculate_path(f)
    results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
        devices, flows_mcg, subframe, action_dicts
    )

    gf_in_mcg = sum(1 for r in results_mcg if r.success and r.stage == "gf")
    mcg_gf_success.append(gf_in_mcg)

    mcg_ds = fig67_success_count(
        flows_mcg, results_mcg, sim.params.slot_duration_ms, "deadline_satisfied"
    )
    mcg_ds_counts.append(mcg_ds)

    # Collision stats
    collision_ctus_counts.append(stats_gb.get('collision_ctus_total', 0))
    singleton_ctus_counts.append(stats_gb.get('singleton_ctus_total', 0))
    total_ctus_seen.append(stats_gb.get('total_ctus_total', sim.params.total_ctus))

# Summary
total_arrivals = sum(arrival_counts)
total_mcg_gf = sum(mcg_gf_success)
total_gb_gf = sum(gb_gf_success)
total_gb_gb = sum(gb_gb_success)
total_mcg_ds = sum(mcg_ds_counts)
total_gb_ds = sum(gb_ds_counts)
total_gb_eligible = sum(gb_eligible_counts)
total_gb_attempted = sum(gb_attempted_counts)

print(f"\n{'=' * 78}")
print(f"Summary over {NUM_SUBFRAMES} subframes ({SCENARIO} {DIST})")
print(f"{'=' * 78}")

print(f"\n[Flow arrivals]")
print(f"  Total arrivals:        {total_arrivals}")
print(f"  Mean per subframe:     {np.mean(arrival_counts):.1f}")
print(f"  Peak subframe:         {max(arrival_counts)} (paper Heavy Beta peak ~1728)")
print(f"  p50/p90/p99:           {np.percentile(arrival_counts,50):.0f} / "
      f"{np.percentile(arrival_counts,90):.0f} / {np.percentile(arrival_counts,99):.0f}")
print(f"  Expected Poisson mean: {num_devices/1000:.1f}")

print(f"\n[BS decoding — GF stage]")
print(f"  MCG-no-GB GF success:  {total_mcg_gf} ({100*total_mcg_gf/max(1,total_arrivals):.1f}% of arrivals)")
print(f"  GB-enhanced GF success:{total_gb_gf} ({100*total_gb_gf/max(1,total_arrivals):.1f}% of arrivals)")
print(f"  Note: GB-enhanced GF should be slightly less than MCG GF due to N_GB > 0 reserving CTUs")

print(f"\n[BS decoding — GB stage]")
print(f"  GB retransmission success: {total_gb_gb}")
print(f"  GB improvement (BS decoded): +{100*(total_gb_gf+total_gb_gb-total_mcg_gf)/max(1,total_mcg_gf):.1f}%")
print(f"  Paper target: +100% (1 time)")

print(f"\n[GB eligibility]")
print(f"  Total GB eligible flows:    {total_gb_eligible}")
print(f"  Total GB attempted:         {total_gb_attempted}")
print(f"  GB success rate (of attempted): {100*total_gb_gb/max(1,total_gb_attempted):.1f}%")
print(f"  GB success rate (of eligible):  {100*total_gb_gb/max(1,total_gb_eligible):.1f}%")

print(f"\n[Deadline-satisfied (5G-side metric)]")
print(f"  MCG-no-GB:  {total_mcg_ds} ({100*total_mcg_ds/max(1,total_arrivals):.1f}% of arrivals)")
print(f"  GB-enhanced: {total_gb_ds} ({100*total_gb_ds/max(1,total_arrivals):.1f}% of arrivals)")
print(f"  5G-side improvement: +{100*(total_gb_ds-total_mcg_ds)/max(1,total_mcg_ds):.1f}%")
print(f"  Paper target: +100%")

print(f"\n[Collision stats]")
total_coll = sum(collision_ctus_counts)
total_sing = sum(singleton_ctus_counts)
total_seen = sum(total_ctus_seen) or 1
print(f"  Collision CTUs: {total_coll} ({100*total_coll/total_seen:.1f}% of total)")
print(f"  Singleton CTUs: {total_sing} ({100*total_sing/total_seen:.1f}% of total)")
print(f"  Idle CTUs:      {total_seen - total_coll - total_sing} ({100*(total_seen-total_coll-total_sing)/total_seen:.1f}% of total)")

# Top peak arrival subframes
arrivals_arr = np.array(arrival_counts)
top_5_idx = np.argsort(arrivals_arr)[-5:][::-1]
print(f"\n[Top 5 peak arrival subframes]")
for rank, idx in enumerate(top_5_idx):
    print(f"  #{rank+1} subframe {idx}: arrivals={arrival_counts[idx]}, "
          f"MCG GF={mcg_gf_success[idx]}, GB GF={gb_gf_success[idx]}, "
          f"GB retrans={gb_gb_success[idx]}, "
          f"GB eligible={gb_eligible_counts[idx] if idx < len(gb_eligible_counts) else 'N/A'}")
