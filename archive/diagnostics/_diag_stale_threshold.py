"""Diagnose effect of different stale discard thresholds on Fig.9(b) gain and Fig.10(d) trend.

Tests multiple gw_wait thresholds to find the sweet spot where:
- Fig.9(b) gain is still ~+82%/+70% (matches paper)
- Fig.10(d) CQF utilization doesn't decline at high load (matches paper trend)
"""
import sys
import numpy as np
sys.path.insert(0, '.')

from reproduction import fig910
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
)
from system_model_v3 import create_system


def test_threshold(threshold, num_subframes=200, counts=None):
    """Test a specific stale threshold and return key metrics."""
    if counts is None:
        counts = [10000, 30000, 50000, 60000]

    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]

    print(f"\n--- Stale threshold: gw_wait > {threshold} ---")
    print(f"{'Count':>8} {'Dist':>8} {'AoS_succ':>10} {'CQF_succ':>10} {'Gain%':>8} "
          f"{'AoS_util':>10} {'CQF_util':>10} {'Imp%':>8}")

    for count in counts:
        for dist in ['beta', 'poisson']:
            # Monkey-patch the stale threshold
            import reproduction.fig910 as mod
            original_fn = mod._is_stale_by_deadline

            def make_stale_fn(thr):
                def _stale(flow, global_slot, params):
                    from reproduction.fig910 import _gateway_arrival_slot
                    gateway_arrival = _gateway_arrival_slot(flow, params)
                    gw_wait = global_slot - gateway_arrival
                    return gw_wait > thr
                return _stale

            mod._is_stale_by_deadline = make_stale_fn(threshold)

            try:
                arrivals = _build_tsn_arrivals(
                    params, count, dist, flow_types, num_subframes,
                    "stratified_frame",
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
            finally:
                mod._is_stale_by_deadline = original_fn

            aos_succ = aos["success"]
            cqf_succ = cqf["success"]
            gain_pct = (aos_succ / cqf_succ - 1) * 100 if cqf_succ > 0 else 0

            aos_util = aos["utilization_modes"]["success_resource"]
            cqf_util = cqf["utilization_modes"]["success_resource"]
            imp_pct = (aos_util / cqf_util - 1) * 100 if cqf_util > 0 else 0

            print(f"{count:>8} {dist:>8} {aos_succ:>10.0f} {cqf_succ:>10.0f} {gain_pct:>8.1f} "
                  f"{aos_util:>10.2f} {cqf_util:>10.2f} {imp_pct:>8.1f}")


if __name__ == "__main__":
    print("Testing different stale discard thresholds for es_cl scenario")
    print("Paper targets: Fig.9(b) gain +82%/+70%, Fig.10(d) improvement 'up to 50%'")
    print("Key: CQF_util should NOT decline at high load (60k)")
    print()

    for thr in [2, 3, 4, 6, 8]:
        test_threshold(thr)
