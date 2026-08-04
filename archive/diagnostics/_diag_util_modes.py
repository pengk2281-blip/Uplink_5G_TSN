"""Compare all 7 utilization modes for cl_la and es_cl to find which produces
DECREASING trend with injection count (matching paper Fig.10 c,d).

Paper Fig.10(c)(d) show DECREASING effective utilization with injection count.
Our current success_resource shows INCREASING — wrong trend.

Test all modes:
  forwarding_only      = success / injected
  queue_occupied       = success_hop_uses / injected_hop_uses
  psfp_partial_metering = success_hop_uses / (injected + α*discarded)
  psfp_metered         = success_hop_uses / (injected + discarded)
  arrival_offered      = success_hop_uses / arrived_hop_uses
  forwarding_resource  = injected / capacity
  success_resource     = success / capacity
"""
import sys
import numpy as np
sys.path.insert(0, '.')

from reproduction import fig910
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
    UTILIZATION_MODE_IDS,
)
from system_model_v3 import create_system


def run_scenario(group_name, flow_types, num_subframes=200, counts=None):
    if counts is None:
        counts = [10000, 30000, 50000, 60000]

    params, _, _, _ = create_system()

    print(f"\n{'='*120}")
    print(f"Scenario: {group_name}")
    print(f"{'='*120}")

    for dist in ['beta', 'poisson']:
        print(f"\n--- Distribution: {dist} ---")
        print(f"{'Count':>8} {'Sched':>8} {'success':>9} {'injected':>9} {'arrived':>9} {'discarded':>9}", end='')
        for mode in UTILIZATION_MODE_IDS:
            print(f" {mode[:14]:>14}", end='')
        print()

        for count in counts:
            arrivals = _build_tsn_arrivals(
                params, count, dist, flow_types, num_subframes,
                "stratified_frame",
            )
            for scheduler in ['aos_cqf', 'cqf']:
                aos_priority = False
                result = _simulate_tsn_scheduler(
                    params, arrivals, scheduler,
                    preserve_arrival_slot=True, carry_gateway_pending=True,
                    aos_priority_order=aos_priority,
                )
                modes = result["utilization_modes"]
                print(f"{count:>8} {scheduler:>8} {result['success']:>9.0f} "
                      f"{result['injected']:>9.0f} {result['arrived']:>9.0f} "
                      f"{result['discarded']:>9.0f}", end='')
                for mode in UTILIZATION_MODE_IDS:
                    print(f" {modes[mode]:>14.2f}", end='')
                print()


if __name__ == "__main__":
    print("Comparing all 7 utilization modes for cl_la and es_cl")
    print("Paper expectation: Fig.10(c)(d) show DECREASING trend with injection count")
    print("Key: find mode where BOTH AoS-CQF and CQF curves DECREASE with count")
    print()

    # Test both scenarios
    for group_name, flow_types in TSN_GROUPS.items():
        run_scenario(group_name, flow_types)
