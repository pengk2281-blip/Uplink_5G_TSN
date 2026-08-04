"""Diagnostic: check GF collision rate, success rate, and GB effectiveness.

Round 42 SIC static track overshoots ALL 4 targets:
  beta_light:   20.38% (target 13.71%, +6.67pp)
  beta_heavy:  158.81% (target 100%, +58.81pp)
  poisson_light: 11.46% (target 8.68%, +2.78pp)
  poisson_heavy: 65.78% (target 40.13%, +25.65pp)

This diagnostic measures per-subframe:
1. Flow arrival count
2. GF success / failure (collision vs SINR)
3. GB eligible / attempted / succeeded
4. GB per-RB flow count and SIC decoding outcome
5. MCG (no-GB) vs GB-enhanced success counts
"""
from __future__ import annotations

import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE


def run_diagnostic(distribution: str, scenario: str, num_subframes: int = 200) -> Dict:
    """Run diagnostic simulation and collect detailed stats."""
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    # Access internal components
    from mcg_gf_noma_v3 import create_mcg_frameworks

    channel_model = sim.channel_model
    frame_structure = sim.frame_structure
    sic_decoder = sim.sic_decoder
    frameworks = create_mcg_frameworks(sim.params, channel_model, frame_structure, sic_decoder)

    # Stats accumulators
    total_flows = 0
    mcg_gf_success = 0
    mcg_gf_failed = 0
    gb_gf_success = 0  # GF success in GB-enhanced framework
    gb_attempted = 0
    gb_succeeded = 0
    gb_failed = 0
    collision_ctus_total = 0
    singleton_ctus_total = 0
    idle_ctus_total = 0
    gb_per_rb_counts: List[int] = []  # flows per RB in GB phase
    gb_sic_success_per_rb: List[int] = []  # SIC successes per RB
    sinr_samples: List[float] = []

    sim.flow_generator.reset()

    for sf in range(num_subframes):
        flows_data = sim.flow_generator.generate_flows(sf, sim.num_subframes)
        if not flows_data:
            continue

        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows_list = list(flows)
        total_flows += len(flows_list)

        import copy

        # MCG (no GB)
        flows_mcg = copy.deepcopy(flows_list)
        results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
            devices, flows_mcg, sf
        )
        mcg_gf_success += sum(1 for r in results_mcg if r.success)
        mcg_gf_failed += len(flows_list) - sum(1 for r in results_mcg if r.success)
        collision_ctus_total += stats_mcg.get('collision_ctus', 0)
        singleton_ctus_total += stats_mcg.get('singleton_ctus', 0)
        idle_ctus_total += stats_mcg.get('idle_ctus', 0)

        # GB-enhanced
        flows_gb = copy.deepcopy(flows_list)
        results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
            devices, flows_gb, sf
        )
        gf_success_gb = sum(1 for r in results_gb if r.success and r.stage == "gf")
        gb_success_gb = sum(1 for r in results_gb if r.success and r.stage == "gb")
        gb_gf_success += gf_success_gb
        gb_attempted += stats_gb.get('gb_attempted', 0)
        gb_succeeded += gb_success_gb
        gb_failed += stats_gb.get('gb_attempted', 0) - gb_success_gb

        # Collect SINR samples from GB results
        for r in results_gb:
            if r.stage == "gb" and r.sinr > 0:
                sinr_samples.append(r.sinr)

    # Compute summary
    mcg_success_rate = mcg_gf_success / max(1, total_flows)
    gb_gf_success_rate = gb_gf_success / max(1, total_flows)
    gb_success_rate = gb_succeeded / max(1, gb_attempted)
    collision_rate = collision_ctus_total / max(1, collision_ctus_total + singleton_ctus_total + idle_ctus_total)

    # Improvement = (gb_total - mcg_total) / mcg_total
    gb_total_success = gb_gf_success + gb_succeeded
    improvement = (gb_total_success - mcg_gf_success) / max(1, mcg_gf_success) * 100

    # SINR distribution
    sinr_db_samples = [10 * np.log10(s) for s in sinr_samples if s > 0]
    sinr_stats = {
        'count': len(sinr_db_samples),
        'mean_db': float(np.mean(sinr_db_samples)) if sinr_db_samples else 0,
        'median_db': float(np.median(sinr_db_samples)) if sinr_db_samples else 0,
        'min_db': float(np.min(sinr_db_samples)) if sinr_db_samples else 0,
        'max_db': float(np.max(sinr_db_samples)) if sinr_db_samples else 0,
        'p10_db': float(np.percentile(sinr_db_samples, 10)) if sinr_db_samples else 0,
        'p90_db': float(np.percentile(sinr_db_samples, 90)) if sinr_db_samples else 0,
    }

    return {
        'distribution': distribution,
        'scenario': scenario,
        'num_subframes': num_subframes,
        'total_flows': total_flows,
        'flows_per_sf': total_flows / num_subframes,
        'mcg_gf_success': mcg_gf_success,
        'mcg_success_rate': mcg_success_rate,
        'gb_gf_success': gb_gf_success,
        'gb_gf_success_rate': gb_gf_success_rate,
        'gb_attempted': gb_attempted,
        'gb_succeeded': gb_succeeded,
        'gb_failed': gb_failed,
        'gb_success_rate': gb_success_rate,
        'gb_total_success': gb_total_success,
        'improvement_pct': improvement,
        'collision_ctus': collision_ctus_total,
        'singleton_ctus': singleton_ctus_total,
        'idle_ctus': idle_ctus_total,
        'collision_rate': collision_rate,
        'sinr_stats': sinr_stats,
    }


def main():
    print("=" * 80)
    print("Round 42 SIC Diagnostic: GF/GB Success Rate Analysis")
    print("=" * 80)
    print()
    print("Hypothesis: SIC + low noise + d^-2 path loss → GB success ~100% → overshoot")
    print()

    scenarios = [
        ("beta", "light", 13.71, "peak"),
        ("beta", "heavy", 100.0, "peak"),
        ("poisson", "light", 8.68, "overall"),
        ("poisson", "heavy", 40.13, "overall"),
    ]

    print(f"  {'Scenario':<16} {'Flows/sf':>8} {'MCG%':>6} {'GB_GF%':>6} {'GBatt':>6} {'GBsuc':>6} "
          f"{'GB%':>6} {'Imp%':>8} {'Tgt':>8} {'Coll%':>6}")
    print(f"  {'-'*16} {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*6}")

    results = {}
    for dist, scen, target, metric in scenarios:
        key = f"{dist}_{scen}"
        try:
            r = run_diagnostic(dist, scen, num_subframes=200)
            print(f"  {key:<16} {r['flows_per_sf']:>7.1f} {r['mcg_success_rate']*100:>5.1f}% "
                  f"{r['gb_gf_success_rate']*100:>5.1f}% {r['gb_attempted']:>5d} {r['gb_succeeded']:>5d} "
                  f"{r['gb_success_rate']*100:>5.1f}% {r['improvement_pct']:>7.1f}% {target:>7.1f}% "
                  f"{r['collision_rate']*100:>5.1f}%")
            results[key] = r
        except Exception as e:
            print(f"  {key:<16} ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[key] = {"error": str(e)}

    # Save
    out_path = Path("archive/logs/_diag_gf_collision.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    # Detailed analysis
    print()
    print("-" * 80)
    print("Detailed Analysis:")
    print("-" * 80)
    for key, r in results.items():
        if 'error' in r:
            continue
        print(f"\n  {key}:")
        print(f"    Flows/sf:          {r['flows_per_sf']:.1f}")
        print(f"    MCG success rate:  {r['mcg_success_rate']*100:.1f}%")
        print(f"    GB GF success:     {r['gb_gf_success_rate']*100:.1f}%")
        print(f"    GB attempted:      {r['gb_attempted']}")
        print(f"    GB succeeded:      {r['gb_succeeded']}")
        print(f"    GB success rate:   {r['gb_success_rate']*100:.1f}%")
        print(f"    Improvement:       {r['improvement_pct']:.1f}%")
        print(f"    Collision rate:    {r['collision_rate']*100:.1f}%")
        print(f"    SINR stats (dB):   mean={r['sinr_stats']['mean_db']:.1f}, "
              f"med={r['sinr_stats']['median_db']:.1f}, "
              f"p10={r['sinr_stats']['p10_db']:.1f}, "
              f"p90={r['sinr_stats']['p90_db']:.1f}")

    # Root cause summary
    print()
    print("-" * 80)
    print("Root Cause Analysis:")
    print("-" * 80)
    for key, r in results.items():
        if 'error' in r:
            continue
        gb_sr = r['gb_success_rate'] * 100
        mcg_sr = r['mcg_success_rate'] * 100
        if gb_sr > 90:
            print(f"  {key}: GB success {gb_sr:.1f}% >> 90% → SIC too effective (noise too low / path loss too weak)")
        elif gb_sr < 30:
            print(f"  {key}: GB success {gb_sr:.1f}% << 30% → SIC too weak (interference too high)")
        else:
            print(f"  {key}: GB success {gb_sr:.1f}% → reasonable range")


if __name__ == "__main__":
    main()
