"""Diagnostic: Doomed flows analysis at 5000 injection CL+LA.

A "doomed flow" is one that:
  1. Passes the gateway queue (not stale, wait <= max_gateway_wait_slots=3)
  2. Gets injected into the TSN network
  3. But misses its end-to-end deadline because the AoS (5G-side age) plus
     TSN forwarding delay exceeds the deadline.

This script runs the TSN-side scheduler with per-flow instrumentation for
both CQF (no AoS gate) and AoS+CQF (with Algorithm 3 admission gate), and
compares how many doomed flows each scheduler produces.
"""

import sys
import copy
import numpy as np
from collections import defaultdict

sys.path.insert(0, r"C:\Users\Administrator\Desktop\test\Uplink_5G_TSN")

from reproduction.core.system_model_v3 import SystemParameters, FlowType, FLOW_CONFIGS, Flow
from reproduction.core.simulation_v4 import paper_aos_gate_allows
from reproduction.fig910 import (
    _build_tsn_arrivals, _tsn_hop_slots, _order_aos_admitted,
    TSN_GROUPS,
)


def _meets_deadline(params, flow, slot):
    """Exact copy of the deadline check from fig910._simulate_tsn_scheduler."""
    generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
    hop_slots = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
    processing_slots = hop_slots * params.tsn_processing_delay_per_hop
    tsn_latency_us = (slot - generation_slot + hop_slots + processing_slots) * params.tsn_slot_duration_us
    age_ms = flow.aos * params.slot_duration_ms
    return age_ms + tsn_latency_us / 1000.0 <= flow.deadline


def run_instrumented_tsn(params, arrivals, scheduler_name):
    """Run TSN scheduler with per-flow tracking. Returns detailed flow records."""
    is_aos = scheduler_name in {"aos_cqf", "aos"}
    tsn_slot_us = params.tsn_slot_duration_us
    gateway_capacity = params.tsn_queue_size  # = 3

    # Build arrivals_by_slot (same as preserve_arrival_slot=True, carry_gateway_pending=True)
    arrivals_by_slot = {}
    max_arrival_slot = 0
    for subframe_flows in arrivals:
        for flow in subframe_flows:
            slot = int(round(flow.generation_time / params.slot_duration_ms))
            gateway_flow = copy.deepcopy(flow)
            gateway_flow.generation_time = slot * params.slot_duration_ms
            arrivals_by_slot.setdefault(slot, []).append(gateway_flow)
            max_arrival_slot = max(max_arrival_slot, slot)

    max_deadline_slots = max(
        int(np.ceil(f.deadline / params.slot_duration_ms))
        for batch in arrivals for f in batch
    )
    final_slot = max_arrival_slot + max_deadline_slots

    pending = []
    records = []  # Per-flow records

    for global_slot in range(final_slot + 1):
        new_arrivals = arrivals_by_slot.get(global_slot, [])
        if new_arrivals:
            pending.extend(sorted(new_arrivals, key=lambda f: (f.generation_time, f.flow_id)))

        if not pending:
            continue

        # Stale check
        max_gateway_wait_slots = 3
        fresh_pending = []
        for flow in pending:
            wait = global_slot - int(round(flow.generation_time / params.slot_duration_ms))
            if wait <= max_gateway_wait_slots:
                fresh_pending.append(flow)
            else:
                records.append({
                    "flow_id": flow.flow_id,
                    "flow_type": flow.flow_type,
                    "aos": flow.aos,
                    "hop_count": _tsn_hop_slots(flow),
                    "gw_wait": wait,
                    "outcome": "stale_discarded",
                    "scheduler": scheduler_name,
                })
        pending = fresh_pending

        if not pending:
            continue

        # AoS gate
        if is_aos:
            candidates = []
            for flow in pending:
                if paper_aos_gate_allows(params, flow, global_slot):
                    candidates.append(flow)
                else:
                    gw_wait = global_slot - int(round(flow.generation_time / params.slot_duration_ms))
                    records.append({
                        "flow_id": flow.flow_id,
                        "flow_type": flow.flow_type,
                        "aos": flow.aos,
                        "hop_count": _tsn_hop_slots(flow),
                        "gw_wait": gw_wait,
                        "outcome": "aos_gate_rejected",
                        "scheduler": scheduler_name,
                    })
            pending = candidates

        if not pending:
            continue

        # Select batch
        if is_aos:
            batch = _order_aos_admitted(pending)[:gateway_capacity]
        else:
            batch = pending[:gateway_capacity]

        selected_ids = {f.flow_id for f in batch}
        pending = [f for f in pending if f.flow_id not in selected_ids]

        # Inject and check deadline
        for flow in batch:
            gw_wait = global_slot - int(round(flow.generation_time / params.slot_duration_ms))
            hop_slots = _tsn_hop_slots(flow)
            meets = _meets_deadline(params, flow, global_slot)
            aos_gate_would_pass = paper_aos_gate_allows(params, flow, global_slot)

            age_ms = flow.aos * params.slot_duration_ms
            gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
            processing_slots = hop_slots * params.tsn_processing_delay_per_hop
            tsn_delay_slots = gw_wait + hop_slots + processing_slots
            total_delay_ms = age_ms + tsn_delay_slots * params.slot_duration_ms
            remaining_at_gateway = flow.deadline - age_ms

            records.append({
                "flow_id": flow.flow_id,
                "flow_type": flow.flow_type,
                "aos": flow.aos,
                "hop_count": hop_slots,
                "gw_wait": gw_wait,
                "outcome": "success" if meets else "doomed_missed_deadline",
                "scheduler": scheduler_name,
                "age_ms": age_ms,
                "tsn_delay_ms": tsn_delay_slots * params.slot_duration_ms,
                "total_delay_ms": total_delay_ms,
                "deadline_ms": flow.deadline,
                "remaining_at_gateway_ms": remaining_at_gateway,
                "aos_gate_would_pass": aos_gate_would_pass,
            })

    return records


def main():
    params = SystemParameters()
    np.random.seed(42)

    injection_count = 5000
    num_subframes = 200
    num_trials = 5
    flow_types = TSN_GROUPS["cl_la"]  # (CLOSED_LOOP, LEVEL_ALARM)

    print("=" * 80)
    print(f"DOOMED FLOW DIAGNOSTIC: CL+LA, {injection_count} injections, {num_trials} trials")
    print("=" * 80)
    print(f"\nSystem parameters:")
    print(f"  slot_duration_ms = {params.slot_duration_ms}")
    print(f"  T_frame          = {params.T_frame}")
    print(f"  tsn_queue_size   = {params.tsn_queue_size} (gateway capacity per slot)")
    print(f"  processing_delay = {params.tsn_processing_delay_per_hop} slots/hop")
    print(f"  CL deadline      = {FLOW_CONFIGS[FlowType.CLOSED_LOOP].deadline_ms} ms = "
          f"{int(FLOW_CONFIGS[FlowType.CLOSED_LOOP].deadline_ms / params.slot_duration_ms)} slots")
    print(f"  LA deadline      = {FLOW_CONFIGS[FlowType.LEVEL_ALARM].deadline_ms} ms = "
          f"{int(FLOW_CONFIGS[FlowType.LEVEL_ALARM].deadline_ms / params.slot_duration_ms)} slots")
    print(f"  AoS model        = stratified_frame, age_mod=10 (ages 0-9)")
    print(f"  CL hop_count     = 3, 4, or 5 (deterministic per flow_id)")
    print(f"  LA hop_count     = 4, 5, or 6 (deterministic per flow_id)")

    for trial in range(num_trials):
        np.random.seed(42 + trial)
        arrivals = _build_tsn_arrivals(
            params, injection_count, "beta", flow_types, num_subframes,
            gateway_aos_model="stratified_frame", age_mod=10,
        )

        # Count total flows by type
        all_flows = [f for batch in arrivals for f in batch]
        cl_count = sum(1 for f in all_flows if f.flow_type == FlowType.CLOSED_LOOP)
        la_count = sum(1 for f in all_flows if f.flow_type == FlowType.LEVEL_ALARM)

        print(f"\n{'='*80}")
        print(f"Trial {trial+1}/{num_trials}: {len(all_flows)} total flows "
              f"(CL={cl_count}, LA={la_count})")
        print(f"{'='*80}")

        # AoS distribution
        aos_dist = defaultdict(int)
        for f in all_flows:
            aos_dist[f.aos] += 1
        print(f"  AoS distribution: {dict(sorted(aos_dist.items()))}")

        # Hop count distribution by type
        for ft_name, ft in [("CL", FlowType.CLOSED_LOOP), ("LA", FlowType.LEVEL_ALARM)]:
            hops = [f.hop_count for f in all_flows if f.flow_type == ft]
            if hops:
                hop_dist = defaultdict(int)
                for h in hops:
                    hop_dist[h] += 1
                print(f"  {ft_name} hop_count distribution: {dict(sorted(hop_dist.items()))}")

        for sched in ["cqf", "aos_cqf"]:
            records = run_instrumented_tsn(params, arrivals, sched)

            # Summarize
            outcomes = defaultdict(int)
            for r in records:
                outcomes[r["outcome"]] += 1

            injected = [r for r in records if r["outcome"] in ("success", "doomed_missed_deadline")]
            doomed = [r for r in records if r["outcome"] == "doomed_missed_deadline"]
            success = [r for r in records if r["outcome"] == "success"]

            print(f"\n  --- {sched.upper()} ---")
            print(f"  Outcomes: {dict(outcomes)}")
            total = len(records)
            print(f"  Success rate: {len(success)}/{total} = {len(success)/total*100:.2f}%")

            if doomed:
                print(f"\n  DOOMED FLOWS: {len(doomed)}")
                # Breakdown by type
                doomed_cl = [d for d in doomed if d["flow_type"] == FlowType.CLOSED_LOOP]
                doomed_la = [d for d in doomed if d["flow_type"] == FlowType.LEVEL_ALARM]
                print(f"    CL doomed: {len(doomed_cl)}")
                print(f"    LA doomed: {len(doomed_la)}")

                # Detailed stats for doomed flows
                for label, doomed_list in [("CL", doomed_cl), ("LA", doomed_la)]:
                    if not doomed_list:
                        continue
                    print(f"\n    {label} doomed flow details ({len(doomed_list)} flows):")
                    aos_vals = [d["aos"] for d in doomed_list]
                    hop_vals = [d["hop_count"] for d in doomed_list]
                    wait_vals = [d["gw_wait"] for d in doomed_list]
                    remaining_vals = [d["remaining_at_gateway_ms"] for d in doomed_list]
                    total_vals = [d["total_delay_ms"] for d in doomed_list]
                    gate_vals = [d["aos_gate_would_pass"] for d in doomed_list]

                    print(f"      AoS (slots):        min={min(aos_vals)}, max={max(aos_vals)}, "
                          f"mean={np.mean(aos_vals):.1f}")
                    print(f"      Hop count:          min={min(hop_vals)}, max={max(hop_vals)}, "
                          f"mean={np.mean(hop_vals):.1f}")
                    print(f"      Gateway wait (slots): min={min(wait_vals)}, max={max(wait_vals)}, "
                          f"mean={np.mean(wait_vals):.1f}")
                    print(f"      Remaining at gw (ms): min={min(remaining_vals):.3f}, "
                          f"max={max(remaining_vals):.3f}, mean={np.mean(remaining_vals):.3f}")
                    print(f"      Total delay (ms):   min={min(total_vals):.3f}, "
                          f"max={max(total_vals):.3f}, mean={np.mean(total_vals):.3f}")
                    gate_pass = sum(1 for g in gate_vals if g)
                    print(f"      AoS gate would pass: {gate_pass}/{len(doomed_list)} "
                          f"({gate_pass/len(doomed_list)*100:.1f}%)")

                    # Show first 10 doomed flows
                    print(f"      First 10 doomed flows:")
                    print(f"      {'ID':>6} {'AoS':>4} {'Hop':>4} {'GwWait':>6} "
                          f"{'RemGW_ms':>9} {'Total_ms':>9} {'Deadline':>9} {'GatePass':>9}")
                    for d in doomed_list[:10]:
                        print(f"      {d['flow_id']:>6} {d['aos']:>4} {d['hop_count']:>4} "
                              f"{d['gw_wait']:>6} {d['remaining_at_gateway_ms']:>9.3f} "
                              f"{d['total_delay_ms']:>9.3f} {d['deadline_ms']:>9.3f} "
                              f"{'Yes' if d['aos_gate_would_pass'] else 'No':>9}")
            else:
                print(f"  No doomed flows.")

            # Check: how many AoS-gate-rejected flows would have been doomed?
            aos_rejected = [r for r in records if r["outcome"] == "aos_gate_rejected"]
            if aos_rejected:
                print(f"\n  AoS gate rejected: {len(aos_rejected)} flows")
                # For these, compute whether they would have been doomed
                would_doom = 0
                for r in aos_rejected:
                    age_ms = r["aos"] * params.slot_duration_ms
                    hop = r["hop_count"]
                    gw_wait = r["gw_wait"]
                    processing = hop * params.tsn_processing_delay_per_hop
                    tsn_ms = (gw_wait + hop + processing) * params.slot_duration_ms
                    total = age_ms + tsn_ms
                    deadline = FLOW_CONFIGS[r["flow_type"]].deadline_ms
                    if total > deadline:
                        would_doom += 1
                print(f"    Would have been doomed: {would_doom}/{len(aos_rejected)} "
                      f"({would_doom/len(aos_rejected)*100:.1f}%)")

    # Summary analysis
    print(f"\n{'='*80}")
    print("ANALYTICAL SUMMARY")
    print(f"{'='*80}")
    print(f"""
For CL+LA with age_mod=10 (AoS range 0-9):
  CL deadline = 2ms = 16 slots
  LA deadline = 5ms = 40 slots
  slot_duration = {params.slot_duration_ms}ms

Worst-case CL flow (AoS=9, hop=5, gw_wait=0):
  age_ms = 9 * 0.125 = 1.125 ms
  tsn_ms = (0 + 5 + 5*0.12) * 0.125 = 0.700 ms
  total  = 1.825 ms <= 2.0 ms  --> PASSES

CL flow (AoS=9, hop=5, gw_wait=1):
  tsn_ms = (1 + 5 + 0.6) * 0.125 = 0.825 ms
  total  = 1.950 ms <= 2.0 ms  --> PASSES (barely)

CL flow (AoS=9, hop=5, gw_wait=2):
  tsn_ms = (2 + 5 + 0.6) * 0.125 = 0.950 ms
  total  = 2.075 ms > 2.0 ms   --> DOOMED

CL flow (AoS=9, hop=4, gw_wait=2):
  tsn_ms = (2 + 4 + 0.48) * 0.125 = 0.810 ms
  total  = 1.935 ms <= 2.0 ms  --> PASSES

CL flow (AoS=8, hop=5, gw_wait=2):
  age_ms = 8 * 0.125 = 1.000 ms
  tsn_ms = (2 + 5 + 0.6) * 0.125 = 0.950 ms
  total  = 1.950 ms <= 2.0 ms  --> PASSES (barely)

Conclusion: doomed CL flows require AoS=9 AND (hop>=5 AND gw_wait>=2) OR
(hop>=4 AND gw_wait>=3). At 5000 injection (low load), gw_wait is typically
0-1 because the gateway capacity (3 flows/slot) far exceeds the arrival rate.

LA flows (deadline=5ms=40 slots) are never doomed with AoS<=9, since even
with max TSN delay (3+6+0.72=9.72 slots=1.215ms), total = 9*0.125+1.215 =
2.340 ms << 5.0 ms.
""")


if __name__ == "__main__":
    main()
