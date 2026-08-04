"""P1 Fix Diagnostic: Try different parameters to reduce high-load overshoot.

Problem: At 60k Beta, AoS improvement = 81% (paper says "up to 50%").
Root cause: AoS gate filters effectively, keeping its queue short.
At high load, CQF's queue grows with doomed flows, success rate drops.

Test variations:
1. gateway_capacity_override = 2 (smaller capacity, more queue wait)
2. gateway_capacity_override = 4 (larger capacity, less queue wait)
3. age_mod = 8 (fewer intrinsically doomed ES flows)
4. age_mod = 9 (intermediate)
5. Add 1-slot buffer to AoS gate (more conservative)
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


def run_one(count, dist, num_subframes=1000, **overrides):
    """Run single AoS+CQF pair, return key metrics."""
    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]

    # Apply overrides to module-level functions if needed
    if 'age_mod' in overrides:
        # Monkey-patch _build_tsn_arrivals via wrapper
        age_mod = overrides['age_mod']
        orig_build = f910._build_tsn_arrivals

        def patched_build(params, total_count, distribution, flow_types, num_subframes, gateway_aos_model):
            return orig_build(params, total_count, distribution, flow_types,
                              num_subframes, gateway_aos_model, age_mod=age_mod)
        f910._build_tsn_arrivals = patched_build
        _build = patched_build
    else:
        _build = _build_tsn_arrivals

    arrivals = _build(params, count, dist, flow_types, num_subframes, "stratified_frame")

    cap_override = overrides.get('gateway_capacity_override', None)
    gate_buffer = overrides.get('gate_buffer_slots', 0)

    if gate_buffer > 0:
        # Wrap paper_aos_gate_allows to add buffer
        from simulation_v4 import paper_aos_gate_allows as orig_gate
        def buffered_gate(params, flow, slot):
            # Add buffer to TSN delay
            from simulation_v4 import paper_aos_gate_allows
            # We can't easily modify the gate formula, so use slot shift
            # to add buffer: evaluate at slot + buffer
            return paper_aos_gate_allows(params, flow, slot + gate_buffer)
        # Monkey-patch in fig910 module
        f910.paper_aos_gate_allows = buffered_gate
        from reproduction import fig910 as f910_patched
        # The _passes_aos_gate closure captures paper_aos_gate_allows at definition time
        # So we need to also patch the simulation_v4 function
        import simulation_v4
        orig_sim_gate = simulation_v4.paper_aos_gate_allows
        def sim_buffered_gate(params, flow, slot):
            from simulation_v4 import SystemParameters
            generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
            g_m_t = (slot + gate_buffer) - generation_slot  # add buffer
            delay_5g_ms = g_m_t * params.slot_duration_ms
            hop_slots = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
            tsn_delay_ms = hop_slots * params.slot_duration_ms
            return delay_5g_ms + tsn_delay_ms <= flow.deadline
        simulation_v4.paper_aos_gate_allows = sim_buffered_gate

    try:
        aos = _simulate_tsn_scheduler(
            params, arrivals, "aos_cqf",
            preserve_arrival_slot=True, carry_gateway_pending=True,
            aos_priority_order=False,
            gateway_capacity_override=cap_override,
        )
        cqf = _simulate_tsn_scheduler(
            params, arrivals, "cqf",
            preserve_arrival_slot=True, carry_gateway_pending=True,
            gateway_capacity_override=cap_override,
        )
    finally:
        # Restore
        if 'age_mod' in overrides:
            f910._build_tsn_arrivals = orig_build
        if gate_buffer > 0:
            simulation_v4.paper_aos_gate_allows = orig_sim_gate

    aos_pm = aos['utilization_modes']['psfp_metered']
    cqf_pm = cqf['utilization_modes']['psfp_metered']
    imp = (aos_pm / cqf_pm - 1) * 100 if cqf_pm > 0 else 0
    return {
        'aos_success': aos['success'],
        'cqf_success': cqf['success'],
        'aos_injected': aos['injected'],
        'cqf_injected': cqf['injected'],
        'aos_pm': aos_pm,
        'cqf_pm': cqf_pm,
        'improvement': imp,
        'gain_count': (aos['success']/cqf['success'] - 1) * 100 if cqf['success'] > 0 else 0,
    }


def main():
    counts = [10000, 30000, 50000, 60000]
    configs = [
        ("baseline (cap=3, age_mod=11)", {}),
        ("cap=2", {'gateway_capacity_override': 2}),
        ("cap=4", {'gateway_capacity_override': 4}),
        ("age_mod=8", {'age_mod': 8}),
        ("age_mod=9", {'age_mod': 9}),
        ("gate_buffer=1", {'gate_buffer_slots': 1}),
    ]

    for label, overrides in configs:
        print(f"\n=== {label} ===")
        print(f"{'Count':>8} {'Dist':>8} {'AoS_pm':>8} {'CQF_pm':>8} {'Imp%':>8} {'GainCount%':>12}")
        for count in counts:
            for dist in ['beta', 'poisson']:
                r = run_one(count, dist, **overrides)
                print(f"{count:>8} {dist:>8} {r['aos_pm']:>8.2f} {r['cqf_pm']:>8.2f} "
                      f"{r['improvement']:>8.1f} {r['gain_count']:>12.1f}")


if __name__ == "__main__":
    main()
