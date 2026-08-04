"""Deeper diagnosis: track pending flow fate."""
import sys
sys.path.insert(0, '.')
import numpy as np
np.random.seed(42)
from system_model_v3 import FlowType, create_system
from reproduction.fig910 import _build_tsn_arrivals, TSN_GROUPS

params, _, _, _ = create_system()

arrivals = _build_tsn_arrivals(params, 60000, "beta", TSN_GROUPS["es_cl"], 1000, "stratified_frame")
total = sum(len(sf) for sf in arrivals)
print(f"Total flows: {total}")

# Manual CQF simulation
import copy
arrivals_by_subframe = {}
for sf_idx, sf_flows in enumerate(arrivals):
    arrivals_by_subframe[sf_idx] = sf_flows

pending = []
arrived_total = 0
injected_total = 0
success = 0
discarded_total = 0
discarded_stale = 0
discarded_overflow = 0
gateway_capacity = params.tsn_queue_size

for subframe in sorted(arrivals_by_subframe):
    subframe_arrivals = sorted(arrivals_by_subframe[subframe], key=lambda f: (f.generation_time, f.flow_id))
    arrival_idx = 0
    for local_slot in range(params.T_frame):
        global_slot = subframe * params.T_frame + local_slot
        while arrival_idx < len(subframe_arrivals):
            flow = subframe_arrivals[arrival_idx]
            flow_slot = int(round(flow.generation_time / params.slot_duration_ms))
            if flow_slot > global_slot:
                break
            pending.append(flow)
            arrived_total += 1
            arrival_idx += 1

        if not pending:
            if arrival_idx < len(subframe_arrivals):
                continue
            break

        max_gateway_wait_slots = 3
        fresh_pending = [f for f in pending if global_slot - int(round(f.generation_time / params.slot_duration_ms)) <= max_gateway_wait_slots]
        fresh_ids = {f.flow_id for f in fresh_pending}
        stale = [f for f in pending if f.flow_id not in fresh_ids]
        if stale:
            discarded_stale += len(stale)
            discarded_total += len(stale)
            pending = fresh_pending

        if not pending:
            continue

        batch = pending[:gateway_capacity]
        selected_ids = {f.flow_id for f in batch}
        pending = [f for f in pending if f.flow_id not in selected_ids]
        injected_total += len(batch)
        for flow in batch:
            gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
            hop = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
            g_m_t = global_slot - gen_slot
            total_slots = g_m_t + hop
            total_ms = total_slots * params.slot_duration_ms
            if total_ms <= flow.deadline:
                success += 1

print(f"\nCQF manual: arrived={arrived_total}, injected={injected_total}, success={success}")
print(f"  discarded_total={discarded_total} (stale={discarded_stale})")
print(f"  remaining pending={len(pending)}")
print(f"  unprocessed={total - arrived_total}")
