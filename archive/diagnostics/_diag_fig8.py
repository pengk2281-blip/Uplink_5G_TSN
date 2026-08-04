"""Diagnostic script for Fig.8 overshoot root cause.

Problem: Paper claims GB-enhanced vs MCG-no-GB improvement is "up to 24.02%"
(Poisson-emphasized). Current reproduction shows +47% in Heavy Poisson
(2x overshoot). This script runs ONE subframe per scenario with BOTH
GB-enhanced MCG-GF-NOMA (proposed) and MCG-GF-NOMA no-GB (baseline),
exposing the GB rescue mechanism and quantifying per-scenario improvement.

Notes:
- Uses same_subframe GB timing (DIAGNOSTIC ONLY) so GB rescue is visible
  in a single subframe. Paper-faithful timing is "next_subframe" (GB runs
  with 1-subframe delay); there, no GB runs in sf=0.
- Reuses run_fig8_schemes environment setup (create_system + paper_eta +
  paper_algorithm + paper_dynamic_repetition + FlowGenerator with t_sub=1000).
- Beta scenario picks sf=400 (Beta(3,4) peak at tau_norm=0.4); Poisson
  scenario uses sf=0 (stationary).
- Observations initialized to zeros (no warm-up history); agent still
  produces a deterministic trained action.
"""

from __future__ import annotations

import copy
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np

# Project root on path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from system_model_v3 import create_system
from mcg_gf_noma_v3 import create_mcg_frameworks
from simulation_v4 import FlowGenerator
from cmappo_v3 import CMAPPOAgent, PPOConfig


SCENARIOS = [
    ("light", "beta", 10000, 400),     # Beta peak at tau_norm=0.4 (sf=400/1000)
    ("light", "poisson", 10000, 0),
    ("heavy", "beta", 50000, 400),
    ("heavy", "poisson", 50000, 0),
]


def load_agent(scenario: str, distribution: str) -> CMAPPOAgent:
    model_path = ROOT / "models" / f"cmappo_{scenario}_{distribution}.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained model: {model_path}")
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))
    return agent


def init_observations(params) -> List[np.ndarray]:
    """Initialize observation history matching run_fig8_schemes (zero obs)."""
    history_length = 4
    obs_history = [
        deque([np.zeros(5, dtype=np.float32)] * history_length,
              maxlen=history_length)
        for _ in range(params.num_cgs)
    ]
    zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
    observations = []
    for cg_id in range(params.num_cgs):
        obs_history[cg_id].append(zero_obs[cg_id])
        observations.append(np.concatenate(list(obs_history[cg_id])))
    return observations


def run_scenario(scenario: str, distribution: str,
                 num_devices: int, sf: int) -> Dict:
    print(f"\n{'=' * 78}")
    print(f"Scenario: {scenario}_{distribution}  (devices={num_devices}, sf={sf})")
    print(f"{'=' * 78}")

    # ---- Environment setup (mirrors run_fig8_schemes) ----
    params, channel_model, frame_structure, sic_decoder = create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    # DIAGNOSTIC: same_subframe so GB actually runs in 1 subframe
    params.gb_retransmission_timing = "same_subframe"

    agent = load_agent(scenario, distribution)
    frameworks = create_mcg_frameworks(
        params, channel_model, frame_structure, sic_decoder
    )

    t_sub = 1000  # paper_t_sub
    fg = FlowGenerator(params, channel_model, num_devices, distribution, t_sub)

    # Generate flows for the chosen subframe
    total_subframes_for_gen = 1000  # Beta tau_norm = sf / 999
    flows_data = fg.generate_flows(sf, total_subframes_for_gen)
    if not flows_data:
        print("  No flows generated for this subframe. Try a different sf.")
        return None
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)

    # Agent action (deterministic)
    observations = init_observations(params)
    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    total_flows = len(flows)

    # ---- Print agent actions ----
    print(f"\nAgent actions (4 CGs):")
    print(f"  {'CG':>4} | {'N_CTU':>6} | {'N_s':>3} | {'N_r':>3} | {'N_GB':>4}")
    print(f"  {'-' * 32}")
    for i, ad in enumerate(action_dicts):
        print(f"  CG{i + 1:>2} | {ad['ctu']:>6} | {ad['offset']:>3} | "
              f"{ad['repetition']:>3} | {ad['gb']:>4}")
    print(f"\nTotal flows generated: {total_flows}")

    # ---- Run GB-enhanced (proposed) ----
    flows_gb = [copy.deepcopy(f) for f in flows]
    results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
        devices, flows_gb, sf, action_dicts
    )

    # ---- Run MCG-no-GB (baseline) ----
    flows_mcg = [copy.deepcopy(f) for f in flows]
    results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
        devices, flows_mcg, sf, action_dicts
    )

    # ---- Diagnostics: GB-enhanced ----
    gf_succ_gb = stats_gb['gf_success']
    gf_fail_gb = stats_gb['gf_failed']
    gb_cand = stats_gb.get('gb_candidate_failed', 0)
    gb_attempt = stats_gb.get('gb_attempted', 0)
    gb_succ = stats_gb.get('gb_success', 0)
    gb_fail = stats_gb.get('gb_failed', 0)
    final_gb = gf_succ_gb + gb_succ

    print(f"\n--- GB-enhanced (proposed) ---")
    print(f"  GF success: {gf_succ_gb} "
          f"({gf_succ_gb / total_flows * 100:.2f}% of total)")
    print(f"  GF failure (need GB rescue): {gf_fail_gb} "
          f"({gf_fail_gb / total_flows * 100:.2f}% of total)")
    print(f"  GB candidate failed (after gb_failure_filter): {gb_cand}")
    print(f"  GB eligible (passed deadline check): {gb_attempt}")
    print(f"  GB success: {gb_succ} "
          f"({gb_succ / max(gb_attempt, 1) * 100:.2f}% of eligible)")
    print(f"  GB failed: {gb_fail}")
    print(f"  Final success (GF + GB): {final_gb}")

    # ---- Diagnostics: MCG-no-GB ----
    gf_succ_mcg = stats_mcg['gf_success']
    gf_fail_mcg = stats_mcg['gf_failed']

    print(f"\n--- MCG-no-GB (baseline) ---")
    print(f"  GF success: {gf_succ_mcg} "
          f"({gf_succ_mcg / total_flows * 100:.2f}% of total)")
    print(f"  GF failure: {gf_fail_mcg} "
          f"({gf_fail_mcg / total_flows * 100:.2f}% of total)")
    print(f"  Final success (GF only, no GB rescue): {gf_succ_mcg}")

    # ---- Per-CG breakdown (GB-enhanced) ----
    cg_stats = stats_gb.get('cg_stats', {})
    print(f"\n--- Per-CG breakdown (GB-enhanced) ---")
    print(f"  {'CG':>4} | {'coll_CTU':>8} | {'idle_CTU':>8} | "
          f"{'sing_CTU':>8} | {'succ':>5} | {'fail':>5}")
    print(f"  {'-' * 52}")
    for cg_id in range(params.num_cgs):
        cg = cg_stats.get(cg_id, {})
        print(f"  CG{cg_id + 1:>2} | {cg.get('collision_ctus', 0):>8} | "
              f"{cg.get('idle_ctus', 0):>8} | "
              f"{cg.get('singleton_ctus', 0):>8} | "
              f"{cg.get('success_flows', 0):>5} | "
              f"{cg.get('failed_flows', 0):>5}")

    improvement = ((final_gb - gf_succ_mcg) / gf_succ_mcg * 100
                   if gf_succ_mcg > 0 else 0.0)
    print(f"\nImprovement: ({final_gb} - {gf_succ_mcg}) / {gf_succ_mcg} * 100 "
          f"= {improvement:.2f}%")

    # CTU utilization summary (GB-enhanced)
    total_ctus = (stats_gb.get('singleton_ctus', 0)
                  + stats_gb.get('collision_ctus', 0)
                  + stats_gb.get('idle_ctus', 0))
    if total_ctus > 0:
        print(f"\nCTU utilization (GB-enhanced):")
        print(f"  singleton: {stats_gb.get('singleton_ctus', 0)} "
              f"({stats_gb.get('singleton_ctus', 0) / total_ctus * 100:.1f}%)")
        print(f"  collision: {stats_gb.get('collision_ctus', 0)} "
              f"({stats_gb.get('collision_ctus', 0) / total_ctus * 100:.1f}%)")
        print(f"  idle:      {stats_gb.get('idle_ctus', 0)} "
              f"({stats_gb.get('idle_ctus', 0) / total_ctus * 100:.1f}%)")

    return {
        'scenario': f"{scenario}_{distribution}",
        'action_dicts': action_dicts,
        'total_flows': total_flows,
        'gf_succ_gb': gf_succ_gb,
        'gf_fail_gb': gf_fail_gb,
        'gb_cand': gb_cand,
        'gb_attempt': gb_attempt,
        'gb_succ': gb_succ,
        'gb_fail': gb_fail,
        'final_gb': final_gb,
        'mcg_succ': gf_succ_mcg,
        'improvement': improvement,
        'collision_ctus': stats_gb.get('collision_ctus', 0),
        'singleton_ctus': stats_gb.get('singleton_ctus', 0),
        'idle_ctus': stats_gb.get('idle_ctus', 0),
        'gf_collision_failed': stats_gb.get('gf_collision_failed', 0),
        'gf_sinr_failed': stats_gb.get('gf_sinr_failed', 0),
    }


def main() -> None:
    np.random.seed(42)

    print("=" * 78)
    print("Fig.8 Overshoot Diagnostic — 1 subframe per scenario")
    print("=" * 78)
    print("DIAGNOSTIC SETTING: gb_retransmission_timing = 'same_subframe'")
    print("  Paper-faithful is 'next_subframe' (GB runs with 1-subframe delay).")
    print("  same_subframe exposes GB rescue capacity in a single snapshot,")
    print("  which is what we need to diagnose the +47% Heavy Poisson overshoot.")
    print("Beta scenarios use sf=400 (Beta(3,4) peak at tau_norm=0.4).")
    print("Poisson scenarios use sf=0 (stationary).")
    print("Agent observations initialized to zeros (no warm-up history).")
    print("=" * 78)

    results = []
    for scenario, distribution, num_devices, sf in SCENARIOS:
        r = run_scenario(scenario, distribution, num_devices, sf)
        if r is not None:
            results.append(r)

    if not results:
        print("\nNo scenarios produced flows. Exiting.")
        return

    # ---- Summary table ----
    print("\n" + "=" * 110)
    print("SUMMARY TABLE")
    print("=" * 110)
    header = (f"{'Scenario':<18} | {'N_r(avg)':>8} | {'N_GB(avg)':>9} | "
              f"{'GF_succ%':>8} | {'GB_elig%':>8} | {'GB_succ%':>8} | "
              f"{'MCG_succ':>8} | {'GB_enh':>7} | {'Improv%':>8}")
    print(header)
    print("-" * 110)
    for r in results:
        nr_avg = float(np.mean([ad['repetition'] for ad in r['action_dicts']]))
        ngb_avg = float(np.mean([ad['gb'] for ad in r['action_dicts']]))
        gf_pct = r['gf_succ_gb'] / r['total_flows'] * 100
        gb_elig_pct = r['gb_attempt'] / r['total_flows'] * 100
        gb_succ_pct = (r['gb_succ'] / r['gb_attempt'] * 100
                       if r['gb_attempt'] > 0 else 0.0)
        print(f"{r['scenario']:<18} | {nr_avg:>8.2f} | {ngb_avg:>9.2f} | "
              f"{gf_pct:>7.2f}% | {gb_elig_pct:>7.2f}% | {gb_succ_pct:>7.2f}% | "
              f"{r['mcg_succ']:>8} | {r['final_gb']:>7} | "
              f"{r['improvement']:>7.2f}%")

    # ---- Cross-scenario observation ----
    print("\n" + "=" * 110)
    print("CROSS-SCENARIO OBSERVATIONS")
    print("=" * 110)
    heavy_poisson = next((r for r in results
                          if r['scenario'] == 'heavy_poisson'), None)
    if heavy_poisson:
        print(f"\nHeavy Poisson (the +47% overshoot scenario):")
        print(f"  total_flows       = {heavy_poisson['total_flows']}")
        print(f"  gf_success        = {heavy_poisson['gf_succ_gb']} "
              f"({heavy_poisson['gf_succ_gb'] / heavy_poisson['total_flows'] * 100:.2f}%)")
        print(f"  gf_failed         = {heavy_poisson['gf_fail_gb']} "
              f"({heavy_poisson['gf_fail_gb'] / heavy_poisson['total_flows'] * 100:.2f}%)")
        print(f"  gb_candidate      = {heavy_poisson['gb_cand']}")
        print(f"  gb_eligible       = {heavy_poisson['gb_attempt']}")
        print(f"  gb_success        = {heavy_poisson['gb_succ']}")
        print(f"  final_gb          = {heavy_poisson['final_gb']}")
        print(f"  mcg_succ (no GB)  = {heavy_poisson['mcg_succ']}")
        print(f"  improvement       = {heavy_poisson['improvement']:.2f}%")
        print(f"  GF collision CTUs = {heavy_poisson['collision_ctus']}")
        print(f"  GF singleton CTUs = {heavy_poisson['singleton_ctus']}")
        print(f"  GF idle CTUs      = {heavy_poisson['idle_ctus']}")
        print(f"  collision_failed  = {heavy_poisson['gf_collision_failed']}")
        print(f"  sinr_failed       = {heavy_poisson['gf_sinr_failed']}")
        print(f"\n  Per-CG N_GB action = "
              f"{[ad['gb'] for ad in heavy_poisson['action_dicts']]}")
        print(f"  Per-CG N_r action  = "
              f"{[ad['repetition'] for ad in heavy_poisson['action_dicts']]}")
        print(f"  Per-CG N_CTU action= "
              f"{[ad['ctu'] for ad in heavy_poisson['action_dicts']]}")


if __name__ == "__main__":
    main()
