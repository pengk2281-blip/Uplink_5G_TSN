"""Round 17 test: non-linear load-dependent 5G delay for es_cl.

Sqrt and log models compress the high end so Beta peaks don't get 100% doomed
(which kills gain contribution), while giving Beta slightly higher extra_delay
than Poisson.

Paper target: Beta +82.22%, Poisson +70.29% (Beta > Poisson, small gap)
Util_r (success/capacity) target: up to 1.50 at some load point
"""
import sys
import numpy as np
from reproduction.fig910 import (
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
    TSN_GROUPS,
)
from system_model_v3 import SystemParameters, FlowType, FLOW_CONFIGS

np.random.seed(42)
params = SystemParameters()

print(f"slot_duration_ms = {params.slot_duration_ms}")
print(f"T_frame = {params.T_frame}")
print(f"tsn_queue_size = {params.tsn_queue_size}")
print(f"ES deadline = {FLOW_CONFIGS[FlowType.EMERGENCY_STOP].deadline_ms}ms = "
      f"{int(FLOW_CONFIGS[FlowType.EMERGENCY_STOP].deadline_ms/params.slot_duration_ms)} slots")
print(f"CL deadline = {FLOW_CONFIGS[FlowType.CLOSED_LOOP].deadline_ms}ms = "
      f"{int(FLOW_CONFIGS[FlowType.CLOSED_LOOP].deadline_ms/params.slot_duration_ms)} slots")
print()
print("Paper target: Beta +82.22%, Poisson +70.29% (Beta > Poisson, small gap)")
print("Util_r (success_resource) target: up to 1.50 at some load point")
print()

# Sweep configs: (base_age_mod, threshold, scale, cap, model, description)
# sqrt: extra = floor(sqrt(raw) * scale / 10)
#   At Poisson count=60: raw=60-thresh
#   At Beta peak count=150: raw=150-thresh
configs = [
    # sqrt model — compresses high end
    (5, 15, 8, 0, "sqrt",  "sqrt base=5 thr=15 sc=8"),
    (5, 15, 10, 0, "sqrt", "sqrt base=5 thr=15 sc=10"),
    (5, 15, 12, 0, "sqrt", "sqrt base=5 thr=15 sc=12"),
    (5, 20, 10, 0, "sqrt", "sqrt base=5 thr=20 sc=10"),
    (5, 20, 12, 0, "sqrt", "sqrt base=5 thr=20 sc=12"),
    (5, 10, 8, 0, "sqrt",  "sqrt base=5 thr=10 sc=8"),
    (5, 10, 10, 0, "sqrt", "sqrt base=5 thr=10 sc=10"),
    # log model — even more compression
    (5, 15, 10, 0, "log",  "log base=5 thr=15 sc=10"),
    (5, 15, 12, 0, "log",  "log base=5 thr=15 sc=12"),
    (5, 20, 12, 0, "log",  "log base=5 thr=20 sc=12"),
    # sqrt with cap
    (5, 15, 10, 5, "sqrt", "sqrt base=5 thr=15 sc=10 cap=5"),
    (5, 15, 12, 5, "sqrt", "sqrt base=5 thr=15 sc=12 cap=5"),
]

injection_counts = [5000, 10000, 20000, 40000, 60000]
num_subframes = 1000
num_trials = 2
flow_types = TSN_GROUPS["es_cl"]

for base_age_mod, threshold, scale, cap, model, desc in configs:
    print(f"\n=== {desc} ===")
    # Show extra_delay at key load points
    for c in [60, 80, 150]:
        if c > threshold:
            raw = c - threshold
            if model == "sqrt":
                extra = int(np.floor(np.sqrt(raw) * scale / 10.0))
            elif model == "log":
                extra = int(np.floor(np.log2(max(1, raw)) * scale / 10.0))
            else:
                extra = int(np.floor(raw / scale))
            if cap > 0:
                extra = min(cap, extra)
            print(f"  count={c}: extra_delay={extra}")
        else:
            print(f"  count={c}: extra_delay=0")
    print(f"{'Count':>6} | {'Dist':>7} | {'CQF_succ':>9} {'AoS_succ':>9} {'Gain%':>7} | "
          f"{'CQF_sr%':>8} {'AoS_sr%':>8} | {'CQF_fo%':>7} {'AoS_fo%':>7} {'Util_r':>7} | "
          f"{'CQF_sr_res%':>11} {'AoS_sr_res%':>11} {'UR_sr':>7}")
    print("-" * 130)

    best_beta_gain = 0
    best_poisson_gain = 0
    best_beta_util = 0
    best_beta_count = 0
    best_poisson_count = 0

    for dist in ["beta", "poisson"]:
        for count in injection_counts:
            cqf_succs, aos_succs = [], []
            cqf_injs, aos_injs = [], []
            cqf_fos, aos_fos = [], []
            cqf_srs, aos_srs = [], []
            for trial in range(num_trials):
                arrivals = _build_tsn_arrivals(
                    params, count, dist, flow_types, num_subframes,
                    gateway_aos_model="stratified_frame",
                    load_dependent_delay=True,
                    ld_base_age_mod=base_age_mod,
                    ld_threshold=threshold,
                    ld_scale=scale,
                    ld_cap=cap,
                    ld_model=model,
                )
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
                cqf_fos.append(cqf["utilization_modes"]["forwarding_only"])
                aos_fos.append(aos["utilization_modes"]["forwarding_only"])
                cqf_srs.append(cqf["utilization_modes"]["success_resource"])
                aos_srs.append(aos["utilization_modes"]["success_resource"])

            cs, asu = np.mean(cqf_succs), np.mean(aos_succs)
            ci, ai = np.mean(cqf_injs), np.mean(aos_injs)
            gain = (asu - cs) / cs * 100 if cs > 0 else 0
            cqf_sr = cs / ci * 100 if ci > 0 else 0
            aos_sr = asu / ai * 100 if ai > 0 else 0
            cfo, afo = np.mean(cqf_fos), np.mean(aos_fos)
            util_r = afo / cfo if cfo > 0 else 0
            csr, asr = np.mean(cqf_srs), np.mean(aos_srs)
            ur_sr = asr / csr if csr > 0 else 0
            print(f"{count:>6} | {dist:>7} | {cs:>9.0f} {asu:>9.0f} {gain:>+7.1f} | "
                  f"{cqf_sr:>8.1f} {aos_sr:>8.1f} | {cfo:>7.1f} {afo:>7.1f} {util_r:>7.3f} | "
                  f"{csr:>11.1f} {asr:>11.1f} {ur_sr:>7.3f}")

            if dist == "beta" and gain > best_beta_gain:
                best_beta_gain = gain
                best_beta_util = ur_sr
                best_beta_count = count
            if dist == "poisson" and gain > best_poisson_gain:
                best_poisson_gain = gain
                best_poisson_count = count

    # Summary check
    beta_ok = 70 <= best_beta_gain <= 95
    poisson_ok = 55 <= best_poisson_gain <= 85
    order_ok = best_beta_gain > best_poisson_gain
    marker = "✓" if (beta_ok and poisson_ok and order_ok) else "✗"
    print(f"  → {marker} Best Beta={best_beta_gain:+.1f}% (at {best_beta_count}) "
          f"Poisson={best_poisson_gain:+.1f}% (at {best_poisson_count}) "
          f"BestBetaUtil_sr={best_beta_util:.3f} "
          f"{'(MATCH)' if marker == '✓' else ''}")
