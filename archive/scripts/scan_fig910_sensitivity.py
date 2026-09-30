"""Fig.9/10 sensitivity scan: es_cl flow mix + injection range.

Tests how different es_cl [ES, CL] probability mixes and injection ranges
affect the Fig.9(b) improvement ratios, to find configurations matching
the paper's 82.22% (Beta) and 70.29% (Poisson).
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reproduction.core.system_model_v3 import create_system, FlowType
from reproduction.fig910 import (
    run_tsn_per_flow_type, _build_tsn_arrivals, _simulate_tsn_scheduler,
    TSN_GROUPS, UTILIZATION_MODE_IDS,
)

NUM_SUBFRAMES = 1000
NUM_TRIALS = 3  # quick scan
INJECTION_COUNTS = [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000]

def compute_improvement_ratios(aos_suc, cqf_suc, modes_aos, modes_cqf):
    """Compute multiple improvement ratio formulas at each injection point."""
    results = []
    for i in range(len(aos_suc)):
        a_s, c_s = aos_suc[i], cqf_suc[i]
        suc_r = (a_s - c_s) / c_s * 100 if c_s > 0 else 0

        fwd_aos = modes_aos.get("forwarding_only", [0]*len(aos_suc))[i]
        fwd_cqf = modes_cqf.get("forwarding_only", [0]*len(aos_suc))[i]
        fwd_r = (fwd_aos - fwd_cqf) / fwd_cqf * 100 if fwd_cqf > 0 else 0

        qocc_aos = modes_aos.get("queue_occupied", [0]*len(aos_suc))[i]
        qocc_cqf = modes_cqf.get("queue_occupied", [0]*len(aos_suc))[i]
        qocc_r = (qocc_aos - qocc_cqf) / qocc_cqf * 100 if qocc_cqf > 0 else 0

        results.append({
            "suc_ratio": suc_r,
            "fwd_ratio": fwd_r,
            "qocc_ratio": qocc_r,
            "fwd_abs": fwd_aos - fwd_cqf,
            "qocc_abs": qocc_aos - qocc_cqf,
            "aos_fwd": fwd_aos,
            "cqf_fwd": fwd_cqf,
            "aos_qocc": qocc_aos,
            "cqf_qocc": qocc_cqf,
        })
    return results


def scan_es_cl_mix(params):
    """Scan different ES/CL probability mixes for es_cl."""
    mixes = [
        (0.5, 0.5, "ES50/CL50"),
        (0.6, 0.4, "ES60/CL40"),
        (0.7, 0.3, "ES70/CL30 (current)"),
        (0.8, 0.2, "ES80/CL20"),
        (0.9, 0.1, "ES90/CL10"),
    ]

    print(f"\n{'='*100}")
    print(f"  es_cl FLOW MIX SENSITIVITY SCAN")
    print(f"  {NUM_SUBFRAMES} subframes, {NUM_TRIALS} trials, {len(INJECTION_COUNTS)} injection points")
    print(f"{'='*100}")

    for es_p, cl_p, label in mixes:
        print(f"\n  Mix: {label}")
        print(f"  {'Inj':>8s} | {'AoS_suc':>8s} {'CQF_suc':>8s} | {'suc_r':>7s} {'fwd_r':>7s} {'qocc_r':>7s} | {'aos_fwd':>8s} {'cqf_fwd':>8s}")
        print(f"  {'-'*85}")

        for dist in ("beta", "poisson"):
            if dist == "beta":
                from reproduction.fig910 import _arrival_counts
            results_data = {"beta": [], "poisson": []}

            # Build arrivals for this mix
            flow_types = TSN_GROUPS["es_cl"]
            for count in INJECTION_COUNTS:
                trial_suc_aos, trial_suc_cqf = [], []
                trial_modes_aos = {m: [] for m in UTILIZATION_MODE_IDS}
                trial_modes_cqf = {m: [] for m in UTILIZATION_MODE_IDS}

                for _ in range(NUM_TRIALS):
                    arrivals = _build_tsn_arrivals(
                        params, count, dist, flow_types, NUM_SUBFRAMES, "stratified_frame"
                    )
                    # Override the mix probabilities
                    # _build_tsn_arrivals uses hardcoded probabilities, so we need
                    # to manually rebuild with our custom mix
                    arrivals_custom = _build_custom_arrivals(
                        params, count, dist, flow_types, NUM_SUBFRAMES,
                        "stratified_frame", es_p, cl_p
                    )
                    aos = _simulate_tsn_scheduler(
                        params, arrivals_custom, "aos_cqf",
                        preserve_arrival_slot=True, aos_priority_order=False
                    )
                    cqf = _simulate_tsn_scheduler(
                        params, arrivals_custom, "cqf",
                        preserve_arrival_slot=True
                    )
                    trial_suc_aos.append(aos["success"])
                    trial_suc_cqf.append(cqf["success"])
                    for m in UTILIZATION_MODE_IDS:
                        trial_modes_aos[m].append(aos["utilization_modes"][m])
                        trial_modes_cqf[m].append(cqf["utilization_modes"][m])

                avg_aos = np.mean(trial_suc_aos)
                avg_cqf = np.mean(trial_suc_cqf)
                avg_modes_aos = {m: np.mean(trial_modes_aos[m]) for m in UTILIZATION_MODE_IDS}
                avg_modes_cqf = {m: np.mean(trial_modes_cqf[m]) for m in UTILIZATION_MODE_IDS}

                suc_r = (avg_aos - avg_cqf) / avg_cqf * 100 if avg_cqf > 0 else 0
                fwd_r = (avg_modes_aos["forwarding_only"] - avg_modes_cqf["forwarding_only"]) / avg_modes_cqf["forwarding_only"] * 100 if avg_modes_cqf["forwarding_only"] > 0 else 0
                qocc_r = (avg_modes_aos["queue_occupied"] - avg_modes_cqf["queue_occupied"]) / avg_modes_cqf["queue_occupied"] * 100 if avg_modes_cqf["queue_occupied"] > 0 else 0

                print(f"  {count:>8d} | {avg_aos:>8.0f} {avg_cqf:>8.0f} | "
                      f"{suc_r:>6.1f}% {fwd_r:>6.1f}% {qocc_r:>6.1f}% | "
                      f"{avg_modes_aos['forwarding_only']:>7.1f}% {avg_modes_cqf['forwarding_only']:>7.1f}%")

            # Find best match to paper targets
            print(f"\n  Best matches to paper 82.22% / 70.29%:")
            for dist in ("beta", "poisson"):
                flow_types = TSN_GROUPS["es_cl"]
                best_82 = ("N/A", -1, -1)
                best_70 = ("N/A", -1, -1)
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

                    for formula, val in [
                        ("suc_r", (avg_aos-avg_cqf)/avg_cqf*100 if avg_cqf else 0),
                        ("fwd_r", (avg_ma["forwarding_only"]-avg_mc["forwarding_only"])/avg_mc["forwarding_only"]*100 if avg_mc["forwarding_only"] else 0),
                        ("qocc_r", (avg_ma["queue_occupied"]-avg_mc["queue_occupied"])/avg_mc["queue_occupied"]*100 if avg_mc["queue_occupied"] else 0),
                    ]:
                        if abs(val - 82.22) < abs(best_82[2] - 82.22):
                            best_82 = (formula, count, val)
                        if abs(val - 70.29) < abs(best_70[2] - 70.29):
                            best_70 = (formula, count, val)

                print(f"    {dist}: closest to 82.22% → {best_82[0]}={best_82[2]:.2f}% at inj={best_82[1]}")
                print(f"    {dist}: closest to 70.29% → {best_70[0]}={best_70[2]:.2f}% at inj={best_70[1]}")


def _build_custom_arrivals(params, total_count, distribution, flow_types,
                           num_subframes, gateway_aos_model, es_p, cl_p):
    """Build TSN arrivals with custom flow type probabilities."""
    from reproduction.fig910 import _arrival_counts, _make_tsn_flow, gateway_aos_slots
    counts = _arrival_counts(total_count, distribution, num_subframes)
    arrivals = []
    flow_id = 0
    probabilities = [es_p, cl_p]

    for sf, count in enumerate(counts):
        subframe_flows = []
        for _ in range(int(count)):
            mix_bucket = flow_id % 10
            flow_type = flow_types[0] if mix_bucket < int(probabilities[0] * 10) else flow_types[1]
            slot = int((flow_id * 5 + sf) % params.T_frame)
            flow = _make_tsn_flow(params, flow_id, flow_type, sf, slot)
            flow.aos = gateway_aos_slots(params, flow, gateway_aos_model)
            subframe_flows.append(flow)
            flow_id += 1
        subframe_flows.sort(key=lambda f: (f.generation_time, f.flow_id))
        arrivals.append(subframe_flows)
    return arrivals


if __name__ == "__main__":
    np.random.seed(42)
    params, _, _, _ = create_system()
    scan_es_cl_mix(params)
