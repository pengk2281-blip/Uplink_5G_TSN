"""Round 15 sweep: test different stale discard strategies with injection-time gate."""
import sys
import numpy as np
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
)
from system_model_v3 import SystemParameters, FlowType

np.random.seed(42)
params = SystemParameters()

# Test with high load only (60k) where gain should be maximum
count = 60000
num_subframes = 1000
num_trials = 2

print(f"Testing es_cl at {count} load with injection-time AoS gate")
print(f"Paper: Beta +82.22%, Poisson +70.29%, Util ratio ~1.50")
print()

# We can't easily change the stale condition without modifying fig910.py,
# so let's test with the current deadline-based stale discard
# and also check what happens with different gateway capacities

for gc_override in [None, 2, 1]:
    label = f"gw_cap={'default(3)' if gc_override is None else gc_override}"
    print(f"\n--- {label} ---")
    print(f"{'Dist':>7} | {'CQF_succ':>9} {'AoS_succ':>9} {'Gain%':>7} | "
          f"{'CQF_inj':>8} {'AoS_inj':>8} | {'CQF_sr%':>7} {'AoS_sr%':>7} {'Util_r':>7}")

    for dist in ["beta", "poisson"]:
        cqf_succs, aos_succs = [], []
        cqf_injs, aos_injs = [], []
        cqf_fo, aos_fo = [], []
        for trial in range(num_trials):
            arrivals = _build_tsn_arrivals(
                params, count, dist,
                TSN_GROUPS["es_cl"], num_subframes,
                gateway_aos_model="stratified_frame",
            )
            cqf = _simulate_tsn_scheduler(
                params, arrivals, scheduler="cqf",
                preserve_arrival_slot=True,
                gateway_capacity_override=gc_override,
            )
            aos = _simulate_tsn_scheduler(
                params, arrivals, scheduler="aos_cqf",
                preserve_arrival_slot=True,
                gateway_capacity_override=gc_override,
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
        print(f"{dist:>7} | {cs:>9.0f} {asu:>9.0f} {gain:>+7.1f} | "
              f"{ci:>8.0f} {ai:>8.0f} | {cqf_sr:>7.1f} {aos_sr:>7.1f} {util_r:>7.3f}")
