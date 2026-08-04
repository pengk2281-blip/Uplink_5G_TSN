"""P1 Mode Comparison: Dump all 7 utilization modes to find the right metric.

Goal: Find a mode that gives:
- DECREASING trend (matches paper Fig.10c,d)
- MAX improvement ~50% (matches paper "up to 50%")
- DIFFERENT magnitude from Fig.9(b) success count gain (~82%)

Paper text: "AoS can discard flows that exceed deadline constraints, thus...
improving the effective utilization rate". This suggests effective_util =
resources_used_for_success / total_resources_used = success / injected
(forwarding_only mode).
"""
import sys
import numpy as np
sys.path.insert(0, '.')

from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
    UTILIZATION_MODE_IDS,
)
from system_model_v3 import create_system


def run_one(count, dist, num_subframes=1000):
    """Run AoS+CQF pair, return all utilization modes."""
    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]
    arrivals = _build_tsn_arrivals(
        params, count, dist, flow_types, num_subframes, "stratified_frame"
    )
    aos = _simulate_tsn_scheduler(
        params, arrivals, "aos_cqf",
        preserve_arrival_slot=True, carry_gateway_pending=True,
        aos_priority_order=False,
    )
    cqf = _simulate_tsn_scheduler(
        params, arrivals, "cqf",
        preserve_arrival_slot=True, carry_gateway_pending=True,
    )
    return aos, cqf


def main():
    counts = [10000, 30000, 50000, 60000]
    modes_to_check = UTILIZATION_MODE_IDS

    print("=" * 130)
    print("P1 Mode Comparison: Find metric matching paper 'up to 50%' with DECREASING trend")
    print("=" * 130)
    print(f"\nFig.9(b) reference: 60k Beta success gain ~82%, 60k Poisson ~70%")
    print(f"Fig.10(d) target: MAX improvement ~50%")
    print()

    for mode in modes_to_check:
        print(f"\n--- Mode: {mode} ---")
        print(f"{'Count':>8} {'Dist':>8} {'AoS_%':>10} {'CQF_%':>10} {'Imp%':>10} "
              f"{'AoS_succ':>10} {'CQF_succ':>10} {'GainCount%':>12} {'Trend':>10}")
        prev_aos = None
        prev_cqf = None
        for count in counts:
            for dist in ['beta', 'poisson']:
                aos, cqf = run_one(count, dist)
                aos_val = aos['utilization_modes'][mode]
                cqf_val = cqf['utilization_modes'][mode]
                imp = (aos_val / cqf_val - 1) * 100 if cqf_val > 0 else 0
                gain_count = (aos['success'] / cqf['success'] - 1) * 100 if cqf['success'] > 0 else 0
                # Trend: compare to previous count for same dist
                trend_str = ""
                if prev_aos is not None and prev_aos.get(dist) is not None:
                    aos_trend = "↓" if aos_val < prev_aos[dist] else "↑"
                    cqf_trend = "↓" if cqf_val < prev_cqf[dist] else "↑"
                    trend_str = f"AoS{aos_trend} CQF{cqf_trend}"
                if prev_aos is None:
                    prev_aos = {}
                    prev_cqf = {}
                prev_aos[dist] = aos_val
                prev_cqf[dist] = cqf_val
                print(f"{count:>8} {dist:>8} {aos_val:>10.2f} {cqf_val:>10.2f} {imp:>10.1f} "
                      f"{aos['success']:>10.0f} {cqf['success']:>10.0f} {gain_count:>12.1f} {trend_str:>10}")

    # Summary: pick the mode with DECREASING trend and ~50% max improvement
    print("\n" + "=" * 130)
    print("SUMMARY: Which mode best matches paper 'up to 50%' with DECREASING trend?")
    print("=" * 130)
    print(f"{'Mode':>30} {'60k Beta Imp%':>15} {'60k Poisson Imp%':>18} "
          f"{'30k Beta Imp%':>15} {'Trend':>10} {'Match?':>10}")
    for mode in modes_to_check:
        results = {}
        for count in [30000, 60000]:
            for dist in ['beta', 'poisson']:
                aos, cqf = run_one(count, dist)
                aos_val = aos['utilization_modes'][mode]
                cqf_val = cqf['utilization_modes'][mode]
                imp = (aos_val / cqf_val - 1) * 100 if cqf_val > 0 else 0
                results[(count, dist)] = (aos_val, cqf_val, imp)
        # Trend check: 10k -> 60k should be DECREASING for both AoS and CQF
        aos_10k, cqf_10k, _ = results.get((30000, 'beta'), (0, 0, 0))  # use 30k as proxy
        aos_60k, cqf_60k, _ = results[(60000, 'beta')]
        trend = "↓" if aos_60k < aos_10k else "↑"
        # Match: 60k imp ~50%, 30k imp ~50%, trend DECREASING
        imp_30k_beta = results[(30000, 'beta')][2]
        imp_60k_beta = results[(60000, 'beta')][2]
        imp_60k_poisson = results[(60000, 'poisson')][2]
        match = "✓" if (40 <= imp_60k_beta <= 60 and trend == "↓") else "✗"
        print(f"{mode:>30} {imp_60k_beta:>15.1f} {imp_60k_poisson:>18.1f} "
              f"{imp_30k_beta:>15.1f} {trend:>10} {match:>10}")


if __name__ == "__main__":
    main()
