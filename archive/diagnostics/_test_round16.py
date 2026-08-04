"""Round 16 comprehensive test: verify all 4 Fig.10 subplots + Fig.9 match paper.

Uses the PRODUCTION code path: carry_gateway_pending=True (matches
run_tsn_per_flow_type in fig910.py and generate_paper_figures_v2.py).

Round 16 fixes (2026-07-18):
1. age_mod=12 for es_cl (was 8) — allows intrinsically doomed flows
2. Stale discard: CQF-cycle-based gw_wait > T_frame (was 4x deadline)
3. AoS gate at ARRIVAL time (was injection-time) per Algorithm 3 L1061
"""
import sys
import numpy as np
from pathlib import Path
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
    FIG910_PROFILE_DEFAULTS,
)
from system_model_v3 import SystemParameters, FlowType

np.random.seed(42)
params = SystemParameters()

print(f"slot_duration_ms = {params.slot_duration_ms}")
print(f"T_frame = {params.T_frame}")
print(f"tsn_queue_size (Q_size) = {params.tsn_queue_size}")
print(f"tsn_processing_delay_per_hop = {params.tsn_processing_delay_per_hop}")
print(f"Profile utilization_mode = {FIG910_PROFILE_DEFAULTS['fig910_public']['utilization_mode']}")
print()

# Paper expectations:
# Fig.9(a) cl_la: "nearly the same" success count (ratio ~1.00)
# Fig.9(b) es_cl: +82.22% Beta, +70.29% Poisson success gain
# Fig.10(a) cl_la latency: "nearly identical" (ratio ~1.00)
# Fig.10(b) es_cl latency: "can decrease" (AoS < CQF, ratio < 1.00)
# Fig.10(c) cl_la utilization: "almost the same" (ratio ~1.00)
# Fig.10(d) es_cl utilization: "up to 50%" (max ratio ~1.50)

injection_counts = [5000, 10000, 20000, 40000, 60000]
num_subframes = 1000
num_trials = 2

for group_name, flow_types in TSN_GROUPS.items():
    print(f"\n{'='*110}")
    print(f"Scenario: {group_name} ({flow_types[0].name}, {flow_types[1].name})")
    print(f"{'='*110}")
    print(f"{'Count':>6} | {'Dist':>7} | {'CQF_succ':>9} {'AoS_succ':>9} {'Gain%':>7} | "
          f"{'CQF_inj':>8} {'AoS_inj':>8} | {'CQF_sr%':>7} {'AoS_sr%':>7} | "
          f"{'CQF_lat':>8} {'AoS_lat':>8} {'Lat_r':>7} | {'CQF_fo%':>7} {'AoS_fo%':>7} {'Util_r':>7}")
    print("-" * 130)

    for dist in ["beta", "poisson"]:
        for count in injection_counts:
            cqf_succs, aos_succs = [], []
            cqf_injs, aos_injs = [], []
            cqf_lats, aos_lats = [], []
            cqf_fos, aos_fos = [], []
            for trial in range(num_trials):
                arrivals = _build_tsn_arrivals(
                    params, count, dist, flow_types, num_subframes,
                    gateway_aos_model="stratified_frame",
                )
                # PRODUCTION CODE PATH: carry_gateway_pending=True
                cqf = _simulate_tsn_scheduler(
                    params, arrivals, scheduler="cqf",
                    preserve_arrival_slot=True,
                    carry_gateway_pending=True,
                    gateway_capacity_override=params.tsn_queue_size,
                )
                aos = _simulate_tsn_scheduler(
                    params, arrivals, scheduler="aos_cqf",
                    preserve_arrival_slot=True,
                    carry_gateway_pending=True,
                    aos_priority_order=False,
                    gateway_capacity_override=params.tsn_queue_size,
                )
                cqf_succs.append(cqf["success"])
                aos_succs.append(aos["success"])
                cqf_injs.append(cqf["injected"])
                aos_injs.append(aos["injected"])
                cqf_lats.append(cqf["latency_us"])
                aos_lats.append(aos["latency_us"])
                cqf_fos.append(cqf["utilization_modes"]["forwarding_only"])
                aos_fos.append(aos["utilization_modes"]["forwarding_only"])

            cs, asu = np.mean(cqf_succs), np.mean(aos_succs)
            ci, ai = np.mean(cqf_injs), np.mean(aos_injs)
            cl, al = np.mean(cqf_lats), np.mean(aos_lats)
            gain = (asu - cs) / cs * 100 if cs > 0 else 0
            cqf_sr = cs / ci * 100 if ci > 0 else 0
            aos_sr = asu / ai * 100 if ai > 0 else 0
            cfo, afo = np.mean(cqf_fos), np.mean(aos_fos)
            lat_r = al / cl if cl > 0 else 0
            util_r = afo / cfo if cfo > 0 else 0
            print(f"{count:>6} | {dist:>7} | {cs:>9.0f} {asu:>9.0f} {gain:>+7.1f} | "
                  f"{ci:>8.0f} {ai:>8.0f} | {cqf_sr:>7.1f} {aos_sr:>7.1f} | "
                  f"{cl:>8.0f} {al:>8.0f} {lat_r:>7.3f} | {cfo:>7.1f} {afo:>7.1f} {util_r:>7.3f}")

print("\n\n" + "=" * 110)
print("PAPER EXPECTATIONS CHECK")
print("=" * 110)
print("Fig.9(a)  cl_la success:  'nearly the same'         → gain ~0% (small)")
print("Fig.9(b)  es_cl success:  Beta +82.22%, Poisson +70.29%  → gain should reach these at high load")
print("Fig.10(a) cl_la latency:  'nearly identical'        → ratio ~1.00")
print("Fig.10(b) es_cl latency:  'can decrease'            → ratio < 1.00 (AoS < CQF)")
print("Fig.10(c) cl_la utilization: 'almost the same'      → ratio ~1.00")
print("Fig.10(d) es_cl utilization: 'up to 50%'            → max ratio ~1.50")
