"""Diagnose AoS gate and deadline check in Fig.9/10."""
import sys
sys.path.insert(0, '.')
import numpy as np
np.random.seed(42)
from system_model_v3 import SystemParameters, FlowType, FLOW_CONFIGS, create_system
from reproduction.fig910 import gateway_aos_slots, _make_tsn_flow, _build_tsn_arrivals, TSN_GROUPS

params, _, _, _ = create_system()

print("System parameters:")
print(f"  slot_duration_ms = {params.slot_duration_ms}")
print(f"  T_frame = {params.T_frame}")
print(f"  tsn_queue_size = {params.tsn_queue_size}")
print(f"  tsn_processing_delay_per_hop = {params.tsn_processing_delay_per_hop}")
print()

print("Flow configs:")
for ft in FlowType:
    cfg = FLOW_CONFIGS[ft]
    print(f"  {ft.name}: deadline_ms={cfg.deadline_ms}, deadline_slots={int(cfg.deadline_ms/params.slot_duration_ms)}, priority={cfg.priority}")
print()

# Build a small cl_la arrival
arrivals = _build_tsn_arrivals(params, 100, "beta", TSN_GROUPS["cl_la"], 10, "stratified_frame")
print("Sample cl_la flows (first non-empty subframe):")
sf0 = next((sf for sf in arrivals if sf), [])
for flow in sf0[:5]:
    gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
    print(f"  flow_id={flow.flow_id}, type={flow.flow_type.name}, gen_slot={gen_slot}, aos={flow.aos}, hop={flow.hop_count}, deadline_ms={flow.deadline}, deadline_slots={flow.deadline_slots}")
    # Check gate at various slots
    for gw_wait in [0, 1, 2, 3, 4, 5]:
        slot = gen_slot + flow.aos + gw_wait  # BS arrival + gateway wait
        g_m_t = slot - gen_slot
        hop = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
        total_slots = g_m_t + hop
        total_ms = total_slots * params.slot_duration_ms
        meets = total_ms <= flow.deadline
        print(f"    gw_wait={gw_wait}: slot={slot}, g_m_t={g_m_t}, hop={hop}, total_slots={total_slots}, total_ms={total_ms:.3f}, deadline={flow.deadline}, meets={meets}")

print()
print("=== es_cl flows ===")
arrivals_es = _build_tsn_arrivals(params, 100, "beta", TSN_GROUPS["es_cl"], 10, "stratified_frame")
sf0 = next((sf for sf in arrivals_es if sf), [])
for flow in sf0[:5]:
    gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
    print(f"  flow_id={flow.flow_id}, type={flow.flow_type.name}, gen_slot={gen_slot}, aos={flow.aos}, hop={flow.hop_count}, deadline_ms={flow.deadline}, deadline_slots={flow.deadline_slots}")
    for gw_wait in [0, 1, 2, 3, 4, 5]:
        slot = gen_slot + flow.aos + gw_wait
        g_m_t = slot - gen_slot
        hop = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
        total_slots = g_m_t + hop
        total_ms = total_slots * params.slot_duration_ms
        meets = total_ms <= flow.deadline
        print(f"    gw_wait={gw_wait}: slot={slot}, g_m_t={g_m_t}, hop={hop}, total_slots={total_slots}, total_ms={total_ms:.3f}, deadline={flow.deadline}, meets={meets}")

