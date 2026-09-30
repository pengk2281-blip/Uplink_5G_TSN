"""Diagnostic: Compare GB eligibility modes (paper_algorithm vs strict_latency).

Quantifies the T_RTT impact on 4 scenarios' success counts.

paper_algorithm: delay = g_m(t) + N_GB + T_pre  (RTT absorbed into g_m(t))
strict_latency:  delay = g_m(t) + N_GB + T_pre + T_RTT  (RTT explicit)

T_RTT = 4 slots = 0.5ms (slot=0.125ms)
Deadlines: ES=1ms, CL=2ms, LA=5ms
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reproduction.core.simulation_v4 import FullSimulationV4

NUM_SUBFRAMES = 200
NUM_RUNS = 3

# 4 scenarios
SCENARIOS = {
    "PoH": {"num_devices": 50000, "distribution": "poisson", "scenario": "heavy"},
    "BeH": {"num_devices": 50000, "distribution": "beta", "scenario": "heavy"},
    "PoL": {"num_devices": 10000, "distribution": "poisson", "scenario": "light"},
    "BeL": {"num_devices": 10000, "distribution": "beta", "scenario": "light"},
}


def run_mode(scenario_name, cfg, gb_model, seed):
    """Run one scenario with specified GB model, return success counts."""
    np.random.seed(seed)

    sim = FullSimulationV4(
        num_devices=cfg['num_devices'],
        num_subframes=NUM_SUBFRAMES,
        distribution=cfg['distribution'],
        scenario=cfg['scenario'],
        gb_eligibility_model=gb_model,
    )

    results = sim.run_5g_side_comparison(num_runs=NUM_RUNS)

    # Total success counts across all subframes
    gb_total = np.sum(results['gb_enhanced_avg'])
    mcg_total = np.sum(results['mcg_no_gb_avg'])
    flow_total = np.sum(results['flow_counts_avg'])

    # GB improvement ratio
    improvement = (gb_total - mcg_total) / mcg_total * 100 if mcg_total > 0 else 0

    return {
        'gb_total': gb_total,
        'mcg_total': mcg_total,
        'flow_total': flow_total,
        'improvement': improvement,
        'gb_per_sf': results['gb_enhanced_avg'],
        'mcg_per_sf': results['mcg_no_gb_avg'],
    }


def main():
    print("=" * 100)
    print("  GB ELIGIBILITY GATE: paper_algorithm vs strict_latency")
    print(f"  T_RTT = 4 slots = 0.5ms, slot_duration = 0.125ms, T_frame = 8")
    print(f"  Deadlines: ES=1ms(8slots), CL=2ms(16slots), LA=5ms(40slots)")
    print(f"  {NUM_SUBFRAMES} subframes, {NUM_RUNS} runs per configuration")
    print("=" * 100)

    all_results = {}

    for sc_name, sc_cfg in SCENARIOS.items():
        print(f"\n{'─'*90}")
        print(f"  {sc_name}: {sc_cfg['distribution']}, {sc_cfg['num_devices']} devices, {sc_cfg['scenario']}")
        print(f"{'─'*90}")

        for gb_model in ("paper_algorithm", "strict_latency"):
            seed = 42
            res = run_mode(sc_name, sc_cfg, gb_model, seed)
            all_results[(sc_name, gb_model)] = res

            print(f"\n  [{gb_model}]")
            print(f"    GB enhanced: {res['gb_total']:.0f} flows")
            print(f"    MCG no GB:   {res['mcg_total']:.0f} flows")
            print(f"    Total flows: {res['flow_total']:.0f}")
            print(f"    GB improvement: {res['improvement']:.2f}%")

        # Delta
        pa = all_results[(sc_name, 'paper_algorithm')]
        sl = all_results[(sc_name, 'strict_latency')]
        gb_delta = pa['gb_total'] - sl['gb_total']
        imp_delta = pa['improvement'] - sl['improvement']
        print(f"\n  Delta (paper_algo - strict_lat):")
        print(f"    GB success count: {gb_delta:+.0f}")
        print(f"    Improvement ratio: {imp_delta:+.2f}pp")

    # Summary table
    print(f"\n\n{'='*100}")
    print(f"  SUMMARY TABLE")
    print(f"{'='*100}")
    print(f"  {'Scenario':>10s} | {'GB(paper)':>10s} | {'GB(strict)':>10s} | {'Delta':>8s} | {'Imp(paper)':>10s} | {'Imp(strict)':>11s} | {'ImpDelta':>9s}")
    print(f"  {'-'*85}")
    for sc in SCENARIOS:
        pa = all_results[(sc, 'paper_algorithm')]
        sl = all_results[(sc, 'strict_latency')]
        gb_d = pa['gb_total'] - sl['gb_total']
        imp_d = pa['improvement'] - sl['improvement']
        print(f"  {sc:>10s} | {pa['gb_total']:>10.0f} | {sl['gb_total']:>10.0f} | {gb_d:>+8.0f} | "
              f"{pa['improvement']:>9.2f}% | {sl['improvement']:>10.2f}% | {imp_d:>+8.2f}pp")

    print(f"\n  Conclusion:")
    print(f"  If strict_latency produces significantly lower GB counts,")
    print(f"  the T_RTT absorption in paper_algorithm is critical for matching paper results.")


if __name__ == "__main__":
    main()
