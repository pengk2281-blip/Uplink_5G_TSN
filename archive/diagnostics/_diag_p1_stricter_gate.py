"""P1 Stricter Gate Test: Make AoS gate stricter to reduce high-load overshoot.

Hypothesis: At high load, AoS gate is too optimistic. Many flows pass gate but
fail E2E due to queue wait. If we make gate stricter (subtract buffer from
deadline), fewer flows pass upfront:
- AoS queue even shorter
- AoS success drops (fewer viable flows)
- Improvement decreases (AoS not as dominant)

Test variations:
1. baseline (no buffer)
2. buffer=0.125ms (1 slot stricter)
3. buffer=0.25ms (2 slots stricter)
4. buffer=0.5ms (4 slots stricter)
5. buffer=1.0ms (8 slots stricter)

Also test: make CQF MORE effective by allowing larger queue capacity.
6. CQF queue capacity override (cap=5, cap=8)
"""
import sys
import numpy as np
sys.path.insert(0, '.')

import reproduction.fig910 as f910
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
)
from system_model_v3 import create_system
import simulation_v4


def run_one(count, dist, num_subframes=1000, gate_buffer_ms=0.0,
            cqf_cap_override=None):
    """Run AoS+CQF pair with optional stricter gate or larger CQF cap."""
    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]

    # Apply gate buffer
    orig_gate = simulation_v4.paper_aos_gate_allows
    if gate_buffer_ms > 0:
        def stricter_gate(params, flow, slot):
            generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
            g_m_t = slot - generation_slot
            delay_5g_ms = g_m_t * params.slot_duration_ms
            hop_slots = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
            tsn_delay_ms = hop_slots * params.slot_duration_ms
            # Stricter: subtract buffer from deadline
            return delay_5g_ms + tsn_delay_ms <= flow.deadline - gate_buffer_ms
        simulation_v4.paper_aos_gate_allows = stricter_gate

    # Override CQF capacity (apply only to CQF, not AoS)
    # We'll do this by running them separately with different overrides
    aos_cap_override = None  # AoS always uses default cap=3
    cqf_cap = cqf_cap_override  # CQF may use larger cap

    arrivals = _build_tsn_arrivals(
        params, count, dist, flow_types, num_subframes, "stratified_frame"
    )

    try:
        aos = _simulate_tsn_scheduler(
            params, arrivals, "aos_cqf",
            preserve_arrival_slot=True, carry_gateway_pending=True,
            aos_priority_order=False,
            gateway_capacity_override=aos_cap_override,
        )
        cqf = _simulate_tsn_scheduler(
            params, arrivals, "cqf",
            preserve_arrival_slot=True, carry_gateway_pending=True,
            gateway_capacity_override=cqf_cap,
        )
    finally:
        simulation_v4.paper_aos_gate_allows = orig_gate

    aos_pm = aos['utilization_modes']['psfp_metered']
    cqf_pm = cqf['utilization_modes']['psfp_metered']
    imp = (aos_pm / cqf_pm - 1) * 100 if cqf_pm > 0 else 0
    return {
        'aos_success': aos['success'],
        'cqf_success': cqf['success'],
        'aos_pm': aos_pm,
        'cqf_pm': cqf_pm,
        'improvement': imp,
        'gain_count': (aos['success']/cqf['success'] - 1) * 100 if cqf['success'] > 0 else 0,
    }


def main():
    counts = [10000, 30000, 50000, 60000]
    configs = [
        ("baseline", 0.0, None),
        ("gate_stricter_0.125ms", 0.125, None),
        ("gate_stricter_0.25ms", 0.25, None),
        ("gate_stricter_0.5ms", 0.5, None),
        ("gate_stricter_1.0ms", 1.0, None),
        ("cqf_cap=5", 0.0, 5),
        ("cqf_cap=8", 0.0, 8),
    ]

    for label, gate_buf, cqf_cap in configs:
        print(f"\n=== {label} ===")
        print(f"{'Count':>8} {'Dist':>8} {'AoS_pm':>8} {'CQF_pm':>8} {'Imp%':>8} "
              f"{'AoS_succ':>10} {'CQF_succ':>10} {'GainCount%':>12}")
        for count in counts:
            for dist in ['beta', 'poisson']:
                r = run_one(count, dist, gate_buffer_ms=gate_buf,
                            cqf_cap_override=cqf_cap)
                print(f"{count:>8} {dist:>8} {r['aos_pm']:>8.2f} {r['cqf_pm']:>8.2f} "
                      f"{r['improvement']:>8.1f} {r['aos_success']:>10.0f} "
                      f"{r['cqf_success']:>10.0f} {r['gain_count']:>12.1f}")


if __name__ == "__main__":
    main()
