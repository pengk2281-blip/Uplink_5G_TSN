"""Round 15 quick test: verify deadline-based stale discard + forwarding_only."""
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
print(f"tsn_queue_size = {params.tsn_queue_size}")
print(f"Profile utilization_mode = {FIG910_PROFILE_DEFAULTS['fig910_public']['utilization_mode']}")
print()

# Test with a few injection counts
injection_counts = [5000, 20000, 40000, 60000]
num_subframes = 1000
num_trials = 2

for group_name, flow_types in TSN_GROUPS.items():
    print(f"\n{'='*90}")
    print(f"Scenario: {group_name} ({flow_types[0].name}, {flow_types[1].name})")
    print(f"{'='*90}")
    print(f"{'Count':>6} | {'Dist':>7} | {'CQF_succ':>9} {'AoS_succ':>9} {'Gain%':>7} | "
          f"{'CQF_inj':>8} {'AoS_inj':>8} | {'CQF_sr%':>7} {'AoS_sr%':>7} {'Util_r':>7}")

    for dist in ["beta", "poisson"]:
        for count in injection_counts:
            cqf_succs, aos_succs = [], []
            cqf_injs, aos_injs = [], []
            cqf_fo, aos_fo = [], []
            for trial in range(num_trials):
                arrivals = _build_tsn_arrivals(
                    params, count, dist, flow_types, num_subframes,
                    gateway_aos_model="stratified_frame",
                )
                cqf = _simulate_tsn_scheduler(
                    params, arrivals, scheduler="cqf",
                    preserve_arrival_slot=True,
                    gateway_capacity_override=params.tsn_queue_size,
                )
                aos = _simulate_tsn_scheduler(
                    params, arrivals, scheduler="aos_cqf",
                    preserve_arrival_slot=True,
                    gateway_capacity_override=params.tsn_queue_size,
                )
                cqf_succs.append(cqf["success"])
                aos_succs.append(aos["success"])
                cqf_injs.append(cqf["injected"])
                aos_injs.append(aos["injected"])
                cqf_fo.append(cqf["utilization_modes"]["forwarding_only"])
                aos_fo.append(aos["utilization_modes"]["forwarding_only"])

            cs, asu = np.mean(cqf_succs), np.mean(aos_succs)
            ci, ai = np.mean(cqf_injs), np.mean(aos_injs)
            gain = (asu - cs) / cs * 100 if cs > 0 else 0
            cqf_sr = cs / ci * 100 if ci > 0 else 0
            aos_sr = asu / ai * 100 if ai > 0 else 0
            cfo, afo = np.mean(cqf_fo), np.mean(aos_fo)
            util_r = afo / cfo if cfo > 0 else 0
            print(f"{count:>6} | {dist:>7} | {cs:>9.0f} {asu:>9.0f} {gain:>+7.1f} | "
                  f"{ci:>8.0f} {ai:>8.0f} | {cqf_sr:>7.1f} {aos_sr:>7.1f} {util_r:>7.3f}")

print("\n\nPaper expectations:")
print("  Fig.9(b) es_cl success gain: Beta +82.22%, Poisson +70.29%")
print("  Fig.10(d) es_cl utilization ratio: up to 1.50 (+50%)")
print("  Fig.10(a) cl_la latency ratio: ~1.00 (nearly identical)")
print("  Fig.10(c) cl_la utilization ratio: ~1.00 (almost the same)")
