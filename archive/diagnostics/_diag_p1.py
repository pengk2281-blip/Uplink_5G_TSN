"""Diagnose AoS vs CQF queue dynamics at production-like parameters.

Production uses 1000 subframes, so 30k injection = 30 flows/sf.
This script replicates that and inspects per-slot queue/wait dynamics
to understand why AoS overshoots paper's "up to 50%" at high load.
"""
import sys
import numpy as np
from collections import defaultdict
sys.path.insert(0, '.')

from reproduction import fig910
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    _gateway_arrival_slot,
    _is_stale_by_deadline,
    TSN_GROUPS,
)
from system_model_v3 import create_system


def diagnose(count, dist='beta', num_subframes=1000):
    """Run single AoS and CQF simulation, instrument queue dynamics."""
    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]

    arrivals = _build_tsn_arrivals(
        params, count, dist, flow_types, num_subframes,
        "stratified_frame",
    )
    print(f"  Arrivals: {sum(len(a) for a in arrivals)} flows over {num_subframes} sf "
          f"= {sum(len(a) for a in arrivals)/num_subframes:.2f} flows/sf")

    aos = _simulate_tsn_scheduler(
        params, arrivals, "aos_cqf",
        preserve_arrival_slot=True, carry_gateway_pending=True,
        aos_priority_order=False,
    )
    cqf = _simulate_tsn_scheduler(
        params, arrivals, "cqf",
        preserve_arrival_slot=True, carry_gateway_pending=True,
    )

    print(f"  AoS: success={aos['success']:.0f}, injected={aos['injected']:.0f}, "
          f"arrived={aos['arrived']:.0f}, discarded={aos['discarded']:.0f}")
    print(f"       forwarding_only={aos['utilization_modes']['forwarding_only']:.2f}% "
          f"psfp_metered={aos['utilization_modes']['psfp_metered']:.2f}% "
          f"success_res={aos['utilization_modes']['success_resource']:.2f}%")
    print(f"  CQF: success={cqf['success']:.0f}, injected={cqf['injected']:.0f}, "
          f"arrived={cqf['arrived']:.0f}, discarded={cqf['discarded']:.0f}")
    print(f"       forwarding_only={cqf['utilization_modes']['forwarding_only']:.2f}% "
          f"psfp_metered={cqf['utilization_modes']['psfp_metered']:.2f}% "
          f"success_res={cqf['utilization_modes']['success_resource']:.2f}%")

    aos_succ = aos['success']
    cqf_succ = cqf['success']
    gain = (aos_succ / cqf_succ - 1) * 100 if cqf_succ > 0 else 0
    imp = (aos['utilization_modes']['psfp_metered'] /
           cqf['utilization_modes']['psfp_metered'] - 1) * 100
    print(f"  Gain (success count): {gain:.1f}%  Improvement (psfp_metered): {imp:.1f}%")
    return aos, cqf


if __name__ == "__main__":
    print("=== Production-like diagnostic: 1000 subframes ===\n")
    for count in [10000, 30000, 50000, 60000]:
        for dist in ['beta', 'poisson']:
            print(f"\n--- {count} {dist} ---")
            diagnose(count, dist)
