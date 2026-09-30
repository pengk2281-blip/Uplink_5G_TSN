"""Diagnostic: Root-cause analysis of GB retransmission providing near-zero benefit.

Investigates WHY (GB-MCG)/MCG ≈ 0.02-0.19% instead of paper's 13.71%.

Hypotheses tested:
  H1: Agent learned N_GB ≈ 0 (GB never triggered)
  H2: GB eligibility gate filters out all GF failures (T_RTT + hop_count too strict)
  H3: GB successes fail the deadline check after HIGH-1 fix
  H4: N_GB > 0 but reserved CTU capacity is too small to serve eligible flows
  H5: GF collision rate is too low for GB to provide meaningful benefit
"""

import sys
import os
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent))

import torch
np.random.seed(42)
torch.manual_seed(42)

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
from reproduction.core.simulation_v4 import (
    FullSimulationV4, _clone_flows, fig67_success_count,
    _paper_e2e_successful_flows, _successful_flows_within_deadline,
)
from reproduction.core.mcg_gf_noma_v3 import (
    create_mcg_frameworks, _gb_eligibility_delay_slots,
    _gb_result_latency_slots, _reserved_ctu_capacity,
)
from reproduction.core.system_model_v3 import create_system, FLOW_CONFIGS, FlowType


SCENARIOS = {
    "BeL": {"num_devices": 10000, "distribution": "beta",   "scenario": "light", "model": "artifacts/legacy_5g/models/cmappo_light_beta.pt"},
    "PoL": {"num_devices": 10000, "distribution": "poisson", "scenario": "light", "model": "artifacts/legacy_5g/models/cmappo_light_poisson.pt"},
    "BeH": {"num_devices": 50000, "distribution": "beta",   "scenario": "heavy", "model": "artifacts/legacy_5g/models/cmappo_heavy_beta.pt"},
    "PoH": {"num_devices": 50000, "distribution": "poisson", "scenario": "heavy", "model": "artifacts/legacy_5g/models/cmappo_heavy_poisson.pt"},
}

NUM_SUBFRAMES = 200  # quick diagnostic
NUM_RUNS = 1


def inspect_agent_policy(model_path):
    """H1: Decode agent's gb_head policy over the full state space."""
    print(f"\n{'='*80}")
    print(f"  H1: Agent policy inspection — {model_path}")
    print(f"{'='*80}")

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(model_path)

    # Probe each actor's gb_head over a grid of synthetic observations
    # Observation: [collision, idle, singleton, success, fail] (5 dims) × 4 history steps = 20 dims
    # We probe by zeroing everything except the "current" step (last 5 dims)
    print(f"\n  Probing each CG's actor gb_head with synthetic observations:")
    print(f"  (current obs = [collision, idle, singleton, success, fail], prior history = 0)")

    test_obs = [
        # [collision, idle, singleton, success, fail]
        np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),  # all zero
        np.array([0.5, 0.3, 0.2, 0.5, 0.5], dtype=np.float32),  # balanced load
        np.array([0.8, 0.0, 0.2, 0.2, 0.8], dtype=np.float32),  # high collision, high fail
        np.array([0.0, 0.8, 0.2, 0.8, 0.2], dtype=np.float32),  # idle heavy, success heavy
        np.array([0.3, 0.3, 0.4, 0.6, 0.4], dtype=np.float32),  # mid load
    ]
    obs_labels = ["all_zero", "balanced", "high_coll_fail", "idle_success", "mid_load"]

    for cg_id in range(config.num_agents):
        actor = agent.actors[cg_id]
        actor.eval()
        print(f"\n  CG{cg_id} (reserved_ctu_slots default = {cg_id}):")
        print(f"    {'Obs label':<18s} | {'ctu':>4s} {'offset':>6s} {'rep':>4s} {'gb':>3s} | "
              f"gb_logits (5 values for gb=0..4)")
        for label, obs5 in zip(obs_labels, test_obs):
            # build 20-dim observation: zeros for history[0..2], obs5 for history[3]
            full_obs = np.zeros(20, dtype=np.float32)
            full_obs[15:20] = obs5
            with torch.no_grad():
                state_t = torch.FloatTensor(full_obs).unsqueeze(0)
                ctu_logits, offset_logits, rep_logits, gb_logits = actor.forward(state_t)
                ctu_a = int(ctu_logits.argmax().item())
                off_a = int(offset_logits.argmax().item())
                rep_a = int(rep_logits.argmax().item())
                gb_a = int(gb_logits.argmax().item())
                # apply action_offset for ctu/offset/rep/gb ranges
                ctu_v = ctu_a + config.ctu_range[0]
                off_v = off_a + config.offset_range[0]
                rep_v = rep_a + config.repetition_range[0]
                gb_v = gb_a + config.gb_range[0]
                # softmax probs for gb
                gb_probs = torch.softmax(gb_logits, dim=-1).cpu().numpy().flatten()
                probs_str = " ".join(f"{p:.2f}" for p in gb_probs)
                print(f"    {label:<18s} | {ctu_v:>4d} {off_v:>6d} {rep_v:>4d} {gb_v:>3d} | "
                      f"[{probs_str}]")


def run_diagnostic_scenario(sc_name, cfg):
    """H2-H5: Run a scenario with the trained agent and instrument GB stats."""
    print(f"\n{'='*80}")
    print(f"  Scenario {sc_name}: {cfg['distribution']}, {cfg['num_devices']} devices, {cfg['scenario']}")
    print(f"  Model: {cfg['model']}")
    print(f"{'='*80}")

    np.random.seed(42)
    torch.manual_seed(42)

    sim = FullSimulationV4(
        num_devices=cfg['num_devices'],
        num_subframes=NUM_SUBFRAMES,
        distribution=cfg['distribution'],
        scenario=cfg['scenario'],
        t_sub=1000,
    )
    # Force paper_dynamic_repetition projection to match training
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(cfg['model'])
    for actor in agent.actors:
        actor.eval()
    agent.critic.eval()

    # Build a fresh framework for instrumentation
    frameworks = create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder
    )

    # Counters across all subframes
    action_gb_counter = Counter()           # N_GB_i values chosen by agent (per CG)
    action_gb_by_cg = defaultdict(Counter)  # N_GB_i per CG
    gf_failed_total = 0
    gb_eligible_total = 0
    gb_attempted_total = 0
    gb_bs_success_total = 0
    gb_e2e_deadline_ok_total = 0
    gb_e2e_deadline_fail_total = 0
    gb_capacity_overflow_total = 0
    flows_total = 0
    flows_by_type = Counter()

    # Track per-flow-type GB eligibility
    eligible_by_type = Counter()
    failed_by_type = Counter()
    bs_success_by_type = Counter()
    deadline_fail_by_type = Counter()

    # latency breakdown for GB-decoded flows
    gb_latency_slots = []
    gb_total_delay_ms = []
    flow_deadline_ms = []

    # Track hop_count distribution for failed flows
    failed_hop_counts = []
    eligible_hop_counts = []

    # Track what N_GB the agent actually picked per CG
    agent_n_gb_per_cg_per_sf = defaultdict(list)

    # Track deadline distribution for GF-failed flows
    failed_deadline_slots = []
    eligible_deadline_slots = []
    failed_eligibility_delay_slots = []  # delay slots computed for failed-eligibility flows

    # History for stacked observations
    from collections import deque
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

    sim.flow_generator.reset()

    for subframe in range(NUM_SUBFRAMES):
        flows_data = sim.flow_generator.generate_flows(subframe, NUM_SUBFRAMES)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows_list = list(flows)
        flows_total += len(flows_list)
        for f in flows_list:
            flows_by_type[f.flow_type.name] += 1

        # Run BFS path setup so hop_count is populated
        for f in flows_list:
            sim.tsn_network.calculate_path(f)

        # Agent selects actions
        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        # Record N_GB choices
        for cg_id, ad in enumerate(action_dicts):
            action_gb_counter[ad['gb']] += 1
            action_gb_by_cg[cg_id][ad['gb']] += 1
            agent_n_gb_per_cg_per_sf[cg_id].append(ad['gb'])

        # ===== GB-ENHANCED PATH =====
        flows_gb = _clone_flows(flows_list)
        # Need to re-run path setup on cloned flows
        for f in flows_gb:
            sim.tsn_network.calculate_path(f)

        results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
            devices, flows_gb, subframe, action_dicts
        )

        # Extract GB stats
        gf_failed = stats_gb.get('gf_failed', 0)
        gb_candidate_failed = stats_gb.get('gb_candidate_failed', 0)
        gb_attempted = stats_gb.get('gb_attempted', 0)
        gb_success = stats_gb.get('gb_success', 0)
        gb_failed = stats_gb.get('gb_failed', 0)

        gf_failed_total += gf_failed
        gb_attempted_total += gb_attempted

        # For each GB result, check if it actually passes e2e deadline
        # We need to instrument this carefully
        # results_gb contains all GF + GB TransmissionResult objects
        # For GB-stage results: stage="gb", success=True/False
        # deadline_satisfied is now False (HIGH-1 fix); we must recompute via _paper_e2e_successful_flows
        gb_results = [r for r in results_gb if r.stage == "gb"]
        for r in gb_results:
            if r.success:
                gb_bs_success_total += 1
                snap = r.flow_snapshot
                if snap is not None:
                    bs_success_by_type[snap.flow_type.name] += 1
                    # Compute e2e latency: r.latency_slots + TSN delay
                    tsn_delay_slots = sim.tsn_network.calculate_tsn_delay(snap)
                    total_latency_ms = (r.latency_slots + tsn_delay_slots) * sim.params.slot_duration_ms
                    gb_latency_slots.append(r.latency_slots)
                    gb_total_delay_ms.append(total_latency_ms)
                    flow_deadline_ms.append(snap.deadline)
                    if total_latency_ms <= snap.deadline:
                        gb_e2e_deadline_ok_total += 1
                    else:
                        gb_e2e_deadline_fail_total += 1
                        deadline_fail_by_type[snap.flow_type.name] += 1
            else:
                pass  # GB decode failed at BS

        # GB capacity overflow = gb_attempted - gb_bs_success - (gb_failed - overflow?)
        # Actually gb_failed includes both decode failures AND capacity overflow.
        # We need a finer breakdown. Compute capacity from the config that was active.
        # For each CG, capacity = _reserved_ctu_capacity(...)
        for cg_id in range(sim.params.num_cgs):
            n_gb = action_dicts[cg_id]['gb']
            if n_gb == 0:
                continue
            cg_cfg = frameworks['gb_enhanced'].cg_configs[cg_id]
            cap = _reserved_ctu_capacity(
                sim.params, n_gb, cg_cfg.get('ctu_count', 0),
                cg_cfg.get('mcg_ctu_slots', 1), cg_cfg.get('total_slot_count', 0)
            )
            # We can't directly attribute overflow per-CG here without more instrumentation,
            # but we have stats_gb buffer_size which tells us how many flows were buffered
            # for next subframe. Those are GB candidates that passed _can_wait_for_gb but
            # were not attempted in THIS subframe.

        # Track buffer size (flows waiting for GB next subframe)
        # stats_gb has 'buffer_size'
        # We won't accumulate this since we only need the eligibility breakdown

        # ===== INSTRUMENT GB ELIGIBILITY GATE =====
        # Replay the eligibility check on flows that GF-failed in this subframe.
        # We need to look at flows_gb to find which ones have gf_failure_reason set.
        gf_failed_flows = [f for f in flows_gb if getattr(f, 'gf_failure_reason', None) is not None]
        for f in gf_failed_flows:
            failed_by_type[f.flow_type.name] += 1
            failed_hop_counts.append(f.hop_count)
            failed_deadline_slots.append(int(f.deadline / sim.params.slot_duration_ms))
            n_gb_for_cg = action_dicts[f.assigned_cg]['gb'] if f.assigned_cg >= 0 else 0
            delay_slots = _gb_eligibility_delay_slots(
                sim.params, f, subframe, n_gb_for_cg
            )
            failed_eligibility_delay_slots.append(delay_slots)
            if n_gb_for_cg > 0:
                total_delay_ms = delay_slots * sim.params.slot_duration_ms
                if total_delay_ms <= f.deadline:
                    gb_eligible_total += 1
                    eligible_by_type[f.flow_type.name] += 1
                    eligible_hop_counts.append(f.hop_count)
                    eligible_deadline_slots.append(int(f.deadline / sim.params.slot_duration_ms))

        # Update observations (same as evaluation path)
        cg_stats = stats_gb.get('cg_stats', {})
        eval_total_ctus = max(1, sim.params.total_ctus)
        eval_total_flows = max(1, len([f for f in flows_gb if f.assigned_cg >= 0]) if flows_gb else 1)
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
            obs_history[cg_id].append(obs)
            new_obs.append(np.concatenate(list(obs_history[cg_id])))
        observations = new_obs

    # ===== REPORT =====
    print(f"\n  --- Aggregate counts over {NUM_SUBFRAMES} subframes ---")
    print(f"  Total flows generated:    {flows_total}")
    print(f"  Flows by type:            {dict(flows_by_type)}")
    print(f"  GF failed flows:          {gf_failed_total}")
    print(f"  GB eligible (pass gate):  {gb_eligible_total}  "
          f"({100*gb_eligible_total/max(1,gf_failed_total):.1f}% of GF failed)")
    print(f"  GB attempted (this sf):   {gb_attempted_total}")
    print(f"  GB BS-decoded success:    {gb_bs_success_total}")
    print(f"  GB e2e deadline OK:       {gb_e2e_deadline_ok_total}")
    print(f"  GB e2e deadline FAIL:     {gb_e2e_deadline_fail_total}")
    print(f"  (BS-decoded but deadline-filtered: "
          f"{gb_bs_success_total - gb_e2e_deadline_ok_total})")

    print(f"\n  --- H1: Agent N_GB action distribution ---")
    print(f"  N_GB counter (all CGs): {dict(action_gb_counter)}")
    for cg_id in range(sim.params.num_cgs):
        print(f"    CG{cg_id} (default reserved={cg_id}): {dict(action_gb_by_cg[cg_id])}")
    avg_gb = sum(k*v for k,v in action_gb_counter.items()) / max(1, sum(action_gb_counter.values()))
    print(f"  Average N_GB across all CG-subframes: {avg_gb:.3f}")

    print(f"\n  --- H2: GB eligibility breakdown by flow type ---")
    print(f"  {'Flow type':<15s} {'GF failed':>10s} {'Eligible':>10s} {'Elig%':>8s}")
    for ft_name in ['EMERGENCY_STOP', 'CLOSED_LOOP', 'LEVEL_ALARM']:
        failed = failed_by_type.get(ft_name, 0)
        elig = eligible_by_type.get(ft_name, 0)
        pct = 100 * elig / max(1, failed)
        print(f"  {ft_name:<15s} {failed:>10d} {elig:>10d} {pct:>7.1f}%")

    print(f"\n  --- H2: Eligibility delay (slots) distribution ---")
    if failed_eligibility_delay_slots:
        arr = np.array(failed_eligibility_delay_slots)
        print(f"  All GF-failed flows delay_slots (incl. T_RTT + hop_count + N_GB):")
        print(f"    min={arr.min()}, max={arr.max()}, mean={arr.mean():.2f}, median={np.median(arr):.0f}")
        print(f"    Percentiles: 25%={np.percentile(arr,25):.0f}, "
              f"75%={np.percentile(arr,75):.0f}, 90%={np.percentile(arr,90):.0f}")
    if eligible_hop_counts:
        print(f"  Hop count of ELIGIBLE flows: min={min(eligible_hop_counts)}, "
              f"max={max(eligible_hop_counts)}, mean={np.mean(eligible_hop_counts):.2f}")
    if failed_hop_counts:
        print(f"  Hop count of FAILED flows:   min={min(failed_hop_counts)}, "
              f"max={max(failed_hop_counts)}, mean={np.mean(failed_hop_counts):.2f}")

    print(f"\n  --- H3: GB deadline filter after HIGH-1 fix ---")
    if gb_bs_success_total > 0:
        print(f"  GB BS-decoded: {gb_bs_success_total}")
        print(f"  Pass e2e deadline: {gb_e2e_deadline_ok_total} "
              f"({100*gb_e2e_deadline_ok_total/gb_bs_success_total:.1f}%)")
        print(f"  Fail e2e deadline: {gb_e2e_deadline_fail_total} "
              f"({100*gb_e2e_deadline_fail_total/gb_bs_success_total:.1f}%)")
        if gb_latency_slots:
            print(f"  GB latency_slots: min={min(gb_latency_slots)}, "
                  f"max={max(gb_latency_slots)}, mean={np.mean(gb_latency_slots):.2f}")
        if gb_total_delay_ms:
            print(f"  GB total e2e delay (ms): min={min(gb_total_delay_ms):.3f}, "
                  f"max={max(gb_total_delay_ms):.3f}, mean={np.mean(gb_total_delay_ms):.3f}")
            print(f"  Flow deadlines (ms):     min={min(flow_deadline_ms):.3f}, "
                  f"max={max(flow_deadline_ms):.3f}, mean={np.mean(flow_deadline_ms):.3f}")
        print(f"  Deadline-fail by type: {dict(deadline_fail_by_type)}")
    else:
        print(f"  No GB BS-decoded successes — H3 cannot be evaluated.")

    # Compute GB benefit
    print(f"\n  --- Final: GB vs MCG benefit ---")
    # Re-run mcg_no_gb on the same flows for direct comparison
    # (We already have gf_failed_total from gb_enhanced; for mcg_no_gb the same flows
    # would gf_fail since GB doesn't help GF — but the GB-enhanced benefit comes from
    # the GB-decoded flows. So an upper bound on benefit is gb_e2e_deadline_ok_total / gf_failed_total.)
    if gf_failed_total > 0:
        recovered = gb_e2e_deadline_ok_total
        upper_bound_benefit_pct = 100 * recovered / max(1, flows_total - gf_failed_total)
        print(f"  GF success (no GB): {flows_total - gf_failed_total}")
        print(f"  GB recovered (e2e deadline OK): {recovered}")
        print(f"  Upper-bound (GB-MCG)/MCG: {upper_bound_benefit_pct:.3f}%")
        print(f"  (paper reports ~13.71% for Beta)")

    return {
        'flows_total': flows_total,
        'gf_failed': gf_failed_total,
        'gb_eligible': gb_eligible_total,
        'gb_attempted': gb_attempted_total,
        'gb_bs_success': gb_bs_success_total,
        'gb_e2e_ok': gb_e2e_deadline_ok_total,
        'gb_e2e_fail': gb_e2e_deadline_fail_total,
        'action_gb_counter': dict(action_gb_counter),
        'failed_by_type': dict(failed_by_type),
        'eligible_by_type': dict(eligible_by_type),
    }


def main():
    print("="*80)
    print("  GB BENEFIT ROOT-CAUSE DIAGNOSTIC")
    print(f"  {NUM_SUBFRAMES} subframes, deterministic policy")
    print("="*80)

    # First inspect agent policy without running sim
    for sc_name, cfg in SCENARIOS.items():
        if os.path.exists(cfg['model']):
            inspect_agent_policy(cfg['model'])
            break  # one is enough — same architecture
        else:
            print(f"  [skip] Model not found: {cfg['model']}")

    # Then run full diagnostic for each scenario
    summary = {}
    for sc_name, cfg in SCENARIOS.items():
        if not os.path.exists(cfg['model']):
            print(f"\n  [skip] Model not found: {cfg['model']}")
            continue
        summary[sc_name] = run_diagnostic_scenario(sc_name, cfg)

    # Summary table
    print(f"\n\n{'='*100}")
    print(f"  CROSS-SCENARIO SUMMARY")
    print(f"{'='*100}")
    print(f"  {'Sc':>4s} {'Flows':>7s} {'GFfail':>7s} {'GBelig':>7s} {'GBatt':>7s} "
          f"{'GBbsOK':>7s} {'GBe2eOK':>8s} {'GBe2eNO':>8s} {'NGB=0%':>7s} {'NGBavg':>7s}")
    print(f"  {'-'*92}")
    for sc_name, s in summary.items():
        ngb_counter = s['action_gb_counter']
        total_actions = sum(ngb_counter.values())
        ngb_zero_pct = 100 * ngb_counter.get(0, 0) / max(1, total_actions)
        avg_ngb = sum(k*v for k,v in ngb_counter.items()) / max(1, total_actions)
        print(f"  {sc_name:>4s} {s['flows_total']:>7d} {s['gf_failed']:>7d} "
              f"{s['gb_eligible']:>7d} {s['gb_attempted']:>7d} "
              f"{s['gb_bs_success']:>7d} {s['gb_e2e_ok']:>8d} {s['gb_e2e_fail']:>8d} "
              f"{ngb_zero_pct:>6.1f}% {avg_ngb:>7.3f}")


if __name__ == "__main__":
    import io
    # Tee output to a UTF-8 file to avoid PowerShell encoding issues
    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()
    log_file = open('diag_gb_rootcause_output.txt', 'w', encoding='utf-8')
    sys.stdout = Tee(sys.stdout, log_file)
    try:
        main()
    finally:
        log_file.close()
