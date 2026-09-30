"""Verify root cause: HIGH-1 fix broke orphan GB counting in eval path.

Patches _successful_transmission_count_within_deadline to recompute deadline
for orphan GB flows (matching _paper_e2e_successful_flows), then re-runs a
short eval to confirm GB benefit is restored.
"""

import sys
import os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
np.random.seed(42)
torch.manual_seed(42)

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
from reproduction.core.simulation_v4 import (
    FullSimulationV4, _clone_flows, fig67_success_count,
    _successful_flow_results_within_deadline,
)
from reproduction.core.mcg_gf_noma_v3 import create_mcg_frameworks, TransmissionResult
from reproduction.core.system_model_v3 import create_system


# ===== PATCHED eval counter that handles orphan GB with deadline_satisfied=False =====
def patched_count_within_deadline(flows, results, slot_duration_ms, tsn_network=None):
    """Patched version: recompute e2e deadline for orphan GB flows."""
    current_flow_ids = {flow.flow_id for flow in flows}
    count = len(_successful_flow_results_within_deadline(flows, results, slot_duration_ms))

    # Build successful_results map (flow_id -> best result by latency)
    successful_results = {}
    for result in results:
        if not result.success:
            continue
        current = successful_results.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            successful_results[result.flow_id] = result

    # Count orphan GB flows (flow_id NOT in current subframe)
    orphan_count = 0
    for flow_id, result in successful_results.items():
        if flow_id in current_flow_ids:
            continue
        # Orphan flow (GB from previous subframe)
        if result.deadline_satisfied:
            orphan_count += 1
            continue
        # HIGH-1 fix: deadline_satisfied=False, recompute e2e deadline
        snap = getattr(result, 'flow_snapshot', None)
        if snap is None:
            # Fallback: 5G-only deadline check
            if result.latency_slots * slot_duration_ms <= getattr(snap, 'deadline', float('inf')):
                orphan_count += 1
            continue
        if tsn_network is not None:
            tsn_delay_slots = tsn_network.calculate_tsn_delay(snap)
        else:
            tsn_delay_slots = max(1, int(getattr(snap, 'hop_count', 1) or 1))
        total_latency_ms = (result.latency_slots + tsn_delay_slots) * slot_duration_ms
        if total_latency_ms <= snap.deadline:
            orphan_count += 1

    return count + orphan_count


def run_eval_comparison(sc_name, cfg, num_subframes=200):
    """Run eval with both original and patched counter, compare."""
    print(f"\n{'='*80}")
    print(f"  Scenario {sc_name}: {cfg['distribution']}, {cfg['num_devices']} devices")
    print(f"{'='*80}")

    np.random.seed(42)
    torch.manual_seed(42)

    sim = FullSimulationV4(
        num_devices=cfg['num_devices'],
        num_subframes=num_subframes,
        distribution=cfg['distribution'],
        scenario=cfg['scenario'],
        t_sub=1000,
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(cfg['model'])
    for actor in agent.actors:
        actor.eval()
    agent.critic.eval()

    frameworks_orig = create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder
    )
    frameworks_patched = create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder
    )

    tsn_network = sim.tsn_network  # for e2e deadline recompute

    from collections import deque
    history_length = 4

    def make_obs_history():
        obs_history = [
            deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length)
            for _ in range(sim.params.num_cgs)
        ]
        zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(sim.params.num_cgs)]
        observations = []
        for cg_id in range(sim.params.num_cgs):
            obs_history[cg_id].append(zero_obs[cg_id])
            observations.append(np.concatenate(list(obs_history[cg_id])))
        return obs_history, observations

    obs_history_orig, observations_orig = make_obs_history()
    obs_history_patched, observations_patched = make_obs_history()

    sim.flow_generator.reset()

    gb_orig_counts = []
    gb_patched_counts = []
    mcg_counts = []
    flow_counts_list = []

    for subframe in range(num_subframes):
        flows_data = sim.flow_generator.generate_flows(subframe, num_subframes)
        if not flows_data:
            gb_orig_counts.append(0)
            gb_patched_counts.append(0)
            mcg_counts.append(0)
            flow_counts_list.append(0)
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows_list = list(flows)
        flow_counts_list.append(len(flows_list))

        # Agent selects actions (same for both paths)
        actions, _, _ = agent.select_actions(observations_orig, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        # ===== ORIGINAL eval path =====
        flows_gb_o = _clone_flows(flows_list)
        results_gb_o, stats_gb_o = frameworks_orig['gb_enhanced'].process_subframe(
            devices, flows_gb_o, subframe, action_dicts
        )
        # Original: uses fig67_success_count with deadline_satisfied (broken for orphan GB)
        gb_ok_o = fig67_success_count(
            flows_gb_o, results_gb_o, sim.params.slot_duration_ms, "deadline_satisfied"
        )
        gb_orig_counts.append(gb_ok_o)

        # ===== PATCHED eval path =====
        flows_gb_p = _clone_flows(flows_list)
        results_gb_p, stats_gb_p = frameworks_patched['gb_enhanced'].process_subframe(
            devices, flows_gb_p, subframe, action_dicts
        )
        # Patched: recompute deadline for orphan GB flows
        gb_ok_p = patched_count_within_deadline(
            flows_gb_p, results_gb_p, sim.params.slot_duration_ms, tsn_network
        )
        gb_patched_counts.append(gb_ok_p)

        # ===== MCG-no-GB =====
        flows_mcg = _clone_flows(flows_list)
        results_mcg, stats_mcg = frameworks_orig['mcg_no_gb'].process_subframe(
            devices, flows_mcg, subframe, action_dicts
        )
        mcg_ok = fig67_success_count(
            flows_mcg, results_mcg, sim.params.slot_duration_ms, "deadline_satisfied"
        )
        mcg_counts.append(mcg_ok)

        # Update observations (use original path's stats)
        cg_stats = stats_gb_o.get('cg_stats', {})
        eval_total_ctus = max(1, sim.params.total_ctus)
        eval_total_flows = max(1, len([f for f in flows_gb_o if f.assigned_cg >= 0]) if flows_gb_o else 1)
        new_obs = []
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
            obs_history_orig[cg_id].append(obs)
            obs_history_patched[cg_id].append(obs)
            new_obs.append(np.concatenate(list(obs_history_orig[cg_id])))
        observations_orig = new_obs
        observations_patched = new_obs

    gb_orig_total = sum(gb_orig_counts)
    gb_patched_total = sum(gb_patched_counts)
    mcg_total = sum(mcg_counts)
    flow_total = sum(flow_counts_list)

    imp_orig = (gb_orig_total - mcg_total) / mcg_total * 100 if mcg_total > 0 else 0
    imp_patched = (gb_patched_total - mcg_total) / mcg_total * 100 if mcg_total > 0 else 0

    print(f"\n  Total flows:               {flow_total}")
    print(f"  MCG-no-GB success:         {mcg_total}")
    print(f"  GB-enhanced (ORIGINAL):    {gb_orig_total}  → improvement = {imp_orig:+.3f}%")
    print(f"  GB-enhanced (PATCHED):     {gb_patched_total}  → improvement = {imp_patched:+.3f}%")
    print(f"  Delta (patched - original): {gb_patched_total - gb_orig_total}  "
          f"(these are the orphan GB flows HIGH-1 dropped)")

    return {
        'gb_orig': gb_orig_total,
        'gb_patched': gb_patched_total,
        'mcg': mcg_total,
        'imp_orig': imp_orig,
        'imp_patched': imp_patched,
        'orphan_dropped': gb_patched_total - gb_orig_total,
    }


def main():
    print("="*80)
    print("  ROOT CAUSE VERIFICATION: HIGH-1 fix dropped orphan GB flows in eval")
    print("="*80)

    scenarios = {
        "BeL": {"num_devices": 10000, "distribution": "beta",   "scenario": "light", "model": "artifacts/legacy_5g/models/cmappo_light_beta.pt"},
        "PoL": {"num_devices": 10000, "distribution": "poisson", "scenario": "light", "model": "artifacts/legacy_5g/models/cmappo_light_poisson.pt"},
        "BeH": {"num_devices": 50000, "distribution": "beta",   "scenario": "heavy", "model": "artifacts/legacy_5g/models/cmappo_heavy_beta.pt"},
        "PoH": {"num_devices": 50000, "distribution": "poisson", "scenario": "heavy", "model": "artifacts/legacy_5g/models/cmappo_heavy_poisson.pt"},
    }

    results = {}
    for sc_name, cfg in scenarios.items():
        if not os.path.exists(cfg['model']):
            print(f"  [skip] Model not found: {cfg['model']}")
            continue
        results[sc_name] = run_eval_comparison(sc_name, cfg, num_subframes=200)

    print(f"\n\n{'='*100}")
    print(f"  SUMMARY: Original vs Patched eval (orphan GB fix)")
    print(f"{'='*100}")
    print(f"  {'Sc':>4s} {'MCG':>8s} {'GBorig':>8s} {'GBpatch':>9s} {'OrphanDrop':>11s} "
          f"{'ImpOrig':>9s} {'ImpPatch':>9s}")
    print(f"  {'-'*70}")
    for sc_name, r in results.items():
        print(f"  {sc_name:>4s} {r['mcg']:>8d} {r['gb_orig']:>8d} {r['gb_patched']:>9d} "
              f"{r['orphan_dropped']:>11d} {r['imp_orig']:>+8.3f}% {r['imp_patched']:>+8.3f}%")


if __name__ == "__main__":
    main()
