"""Quick Fig.9/10 sensitivity scan: es_cl flow mix (single pass, no best-match search)."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reproduction.core.system_model_v3 import create_system, FlowType
from reproduction.fig910 import (
    _build_tsn_arrivals, _simulate_tsn_scheduler,
    TSN_GROUPS, UTILIZATION_MODE_IDS, _arrival_counts, _make_tsn_flow, gateway_aos_slots,
)

NUM_SUBFRAMES = 1000
NUM_TRIALS = 3
INJECTION_COUNTS = [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000]


def _build_custom_arrivals(params, total_count, distribution, flow_types,
                           num_subframes, gateway_aos_model, es_p, cl_p):
    counts = _arrival_counts(total_count, distribution, num_subframes)
    arrivals = []
    flow_id = 0
    for sf, count in enumerate(counts):
        subframe_flows = []
        for _ in range(int(count)):
            mix_bucket = flow_id % 10
            flow_type = flow_types[0] if mix_bucket < int(es_p * 10) else flow_types[1]
            slot = int((flow_id * 5 + sf) % params.T_frame)
            flow = _make_tsn_flow(params, flow_id, flow_type, sf, slot)
            flow.aos = gateway_aos_slots(params, flow, gateway_aos_model)
            subframe_flows.append(flow)
            flow_id += 1
        subframe_flows.sort(key=lambda f: (f.generation_time, f.flow_id))
        arrivals.append(subframe_flows)
    return arrivals


def main():
    np.random.seed(42)
    params, _, _, _ = create_system()

    mixes = [
        (0.5, 0.5, "ES50/CL50"),
        (0.6, 0.4, "ES60/CL40"),
        (0.7, 0.3, "ES70/CL30 (current)"),
        (0.8, 0.2, "ES80/CL20"),
        (0.9, 0.1, "ES90/CL10"),
    ]

    flow_types = TSN_GROUPS["es_cl"]

    print(f"{'='*100}")
    print(f"  es_cl FLOW MIX SENSITIVITY (quick single-pass)")
    print(f"  {NUM_SUBFRAMES}sf, {NUM_TRIALS}trials, {len(INJECTION_COUNTS)} injection points")
    print(f"{'='*100}")

    for es_p, cl_p, label in mixes:
        print(f"\n  Mix: {label} (ES={es_p}, CL={cl_p})")
        print(f"  {'Dist':>8s} {'Inj':>8s} | {'AoS_suc':>8s} {'CQF_suc':>8s} | {'suc_r':>7s} {'fwd_r':>7s} {'qocc_r':>7s}")
        print(f"  {'-'*70}")

        for dist in ("beta", "poisson"):
            for count in INJECTION_COUNTS:
                trial_suc_aos, trial_suc_cqf = [], []
                trial_modes_aos = {m: [] for m in UTILIZATION_MODE_IDS}
                trial_modes_cqf = {m: [] for m in UTILIZATION_MODE_IDS}

                for _ in range(NUM_TRIALS):
                    arrivals = _build_custom_arrivals(
                        params, count, dist, flow_types, NUM_SUBFRAMES,
                        "stratified_frame", es_p, cl_p
                    )
                    aos = _simulate_tsn_scheduler(
                        params, arrivals, "aos_cqf",
                        preserve_arrival_slot=True, aos_priority_order=False
                    )
                    cqf = _simulate_tsn_scheduler(
                        params, arrivals, "cqf",
                        preserve_arrival_slot=True
                    )
                    trial_suc_aos.append(aos["success"])
                    trial_suc_cqf.append(cqf["success"])
                    for m in UTILIZATION_MODE_IDS:
                        trial_modes_aos[m].append(aos["utilization_modes"][m])
                        trial_modes_cqf[m].append(cqf["utilization_modes"][m])

                avg_aos = np.mean(trial_suc_aos)
                avg_cqf = np.mean(trial_suc_cqf)
                avg_ma = {m: np.mean(trial_modes_aos[m]) for m in UTILIZATION_MODE_IDS}
                avg_mc = {m: np.mean(trial_modes_cqf[m]) for m in UTILIZATION_MODE_IDS}

                suc_r = (avg_aos - avg_cqf) / avg_cqf * 100 if avg_cqf > 0 else 0
                fwd_r = (avg_ma["forwarding_only"] - avg_mc["forwarding_only"]) / avg_mc["forwarding_only"] * 100 if avg_mc["forwarding_only"] > 0 else 0
                qocc_r = (avg_ma["queue_occupied"] - avg_mc["queue_occupied"]) / avg_mc["queue_occupied"] * 100 if avg_mc["queue_occupied"] > 0 else 0

                print(f"  {dist:>8s} {count:>8d} | {avg_aos:>8.0f} {avg_cqf:>8.0f} | "
                      f"{suc_r:>6.1f}% {fwd_r:>6.1f}% {qocc_r:>6.1f}%")


if __name__ == "__main__":
    main()
