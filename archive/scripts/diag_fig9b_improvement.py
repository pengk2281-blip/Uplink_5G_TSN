"""Fig.9(b) improvement ratio formula diagnosis.

The paper claims Fig.9(b) shows AoS+CQF improves over CQF by:
  - 82.22% for Beta distribution
  - 70.29% for Poisson distribution

This script computes multiple improvement ratio formulas at every injection
point to determine which formula the paper likely used.
"""

import pickle
import sys
from pathlib import Path

PKL_PATH = Path("artifacts/legacy_5g/results/paper_figures_results.pkl")

def load_results():
    with open(PKL_PATH, "rb") as f:
        return pickle.load(f)

def diagnose(package):
    fig910 = package["fig9_10"]
    config = package.get("config", {})
    print(f"Results file: {PKL_PATH}")
    print(f"Config: subframes={config.get('num_subframes')}, "
          f"trials={config.get('tsn_trials')}, "
          f"util_mode={config.get('utilization_mode')}, "
          f"aos_model={config.get('gateway_aos_model')}")
    print()

    for dist in ("beta", "poisson"):
        print(f"{'='*80}")
        print(f"  es_cl — {dist.upper()} distribution")
        print(f"{'='*80}")
        group = fig910["es_cl"]
        d = group[dist]
        inj = group["injection_counts"]
        aos_suc = d["aos_cqf_success"]
        cqf_suc = d["cqf_success"]
        aos_lat = d["aos_cqf_latency"]
        cqf_lat = d["cqf_latency"]

        # Get utilization modes
        modes_aos = d.get("aos_cqf_utilization_modes", {})
        modes_cqf = d.get("cqf_utilization_modes", {})

        header = (f"{'Inj':>8s} | {'AoS_suc':>10s} {'CQF_suc':>10s} | "
                  f"{'suc_ratio':>10s} | {'fwd_ratio':>10s} {'qocc_ratio':>10s} | "
                  f"{'fwd_abs':>8s} {'qocc_abs':>8s} | "
                  f"{'lat_imp':>8s}")
        print(header)
        print("-" * len(header))

        best_suc = (-1, -1, -1)
        best_fwd = (-1, -1, -1)
        best_qocc = (-1, -1, -1)

        for i, n in enumerate(inj):
            a_s = aos_suc[i]
            c_s = cqf_suc[i]

            # Formula 1: success count improvement ratio
            suc_ratio = (a_s - c_s) / c_s * 100 if c_s > 0 else 0

            # Formula 2: forwarding_only utilization improvement ratio
            fwd_aos = modes_aos.get("forwarding_only", [0]*len(inj))[i] if "forwarding_only" in modes_aos else 0
            fwd_cqf = modes_cqf.get("forwarding_only", [0]*len(inj))[i] if "forwarding_only" in modes_cqf else 0
            fwd_ratio = (fwd_aos - fwd_cqf) / fwd_cqf * 100 if fwd_cqf > 0 else 0

            # Formula 3: queue_occupied utilization improvement ratio
            qocc_aos = modes_aos.get("queue_occupied", [0]*len(inj))[i] if "queue_occupied" in modes_aos else 0
            qocc_cqf = modes_cqf.get("queue_occupied", [0]*len(inj))[i] if "queue_occupied" in modes_cqf else 0
            qocc_ratio = (qocc_aos - qocc_cqf) / qocc_cqf * 100 if qocc_cqf > 0 else 0

            # Formula 4: absolute forwarding_only utilization difference
            fwd_abs = fwd_aos - fwd_cqf

            # Formula 5: absolute queue_occupied utilization difference
            qocc_abs = qocc_aos - qocc_cqf

            # Formula 6: latency improvement
            lat_imp = (cqf_lat[i] - aos_lat[i]) / cqf_lat[i] * 100 if cqf_lat[i] > 0 else 0

            print(f"{n:>8d} | {a_s:>10.1f} {c_s:>10.1f} | "
                  f"{suc_ratio:>9.2f}% | {fwd_ratio:>9.2f}% {qocc_ratio:>9.2f}% | "
                  f"{fwd_abs:>7.2f}pp {qocc_abs:>7.2f}pp | "
                  f"{lat_imp:>7.2f}%")

            # Track best matches to paper values
            if suc_ratio > best_suc[2]:
                best_suc = (n, dist, suc_ratio)
            if fwd_ratio > best_fwd[2]:
                best_fwd = (n, dist, fwd_ratio)
            if qocc_ratio > best_qocc[2]:
                best_qocc = (n, dist, qocc_ratio)

        print()
        print(f"  Max success count improvement:  {best_suc[2]:.2f}% at injection={best_suc[0]}")
        print(f"  Max forwarding_only improvement: {best_fwd[2]:.2f}% at injection={best_fwd[0]}")
        print(f"  Max queue_occupied improvement:  {best_qocc[2]:.2f}% at injection={best_qocc[0]}")
        print()

    # Now search for exact matches to paper's 82.22% and 70.29%
    print(f"\n{'='*80}")
    print(f"  CROSS-REFERENCE: Searching for paper's 82.22% and 70.29%")
    print(f"{'='*80}")

    for dist in ("beta", "poisson"):
        group = fig910["es_cl"]
        d = group[dist]
        inj = group["injection_counts"]
        aos_suc = d["aos_cqf_success"]
        cqf_suc = d["cqf_success"]
        modes_aos = d.get("aos_cqf_utilization_modes", {})
        modes_cqf = d.get("cqf_utilization_modes", {})

        print(f"\n  {dist.upper()}:")
        for i, n in enumerate(inj):
            a_s, c_s = aos_suc[i], cqf_suc[i]
            suc_r = (a_s - c_s) / c_s * 100 if c_s > 0 else 0

            fwd_aos = modes_aos.get("forwarding_only", [0]*len(inj))[i] if "forwarding_only" in modes_aos else 0
            fwd_cqf = modes_cqf.get("forwarding_only", [0]*len(inj))[i] if "forwarding_only" in modes_cqf else 0
            fwd_r = (fwd_aos - fwd_cqf) / fwd_cqf * 100 if fwd_cqf > 0 else 0

            qocc_aos = modes_aos.get("queue_occupied", [0]*len(inj))[i] if "queue_occupied" in modes_aos else 0
            qocc_cqf = modes_cqf.get("queue_occupied", [0]*len(inj))[i] if "queue_occupied" in modes_cqf else 0
            qocc_r = (qocc_aos - qocc_cqf) / qocc_cqf * 100 if qocc_cqf > 0 else 0

            # Check proximity to paper values
            for target_name, target_val in [("82.22%", 82.22), ("70.29%", 70.29)]:
                for formula_name, val in [("suc_ratio", suc_r), ("fwd_ratio", fwd_r), ("qocc_ratio", qocc_r)]:
                    if abs(val - target_val) < 3.0:
                        print(f"    MATCH: {formula_name}={val:.2f}% ≈ {target_name} at injection={n}")

    # Also check cl_la for Fig.9(a) "nearly the same"
    print(f"\n{'='*80}")
    print(f"  cl_la — verification of 'nearly the same'")
    print(f"{'='*80}")
    for dist in ("beta", "poisson"):
        group = fig910["cl_la"]
        d = group[dist]
        inj = group["injection_counts"]
        aos_suc = d["aos_cqf_success"]
        cqf_suc = d["cqf_success"]
        modes_aos = d.get("aos_cqf_utilization_modes", {})
        modes_cqf = d.get("cqf_utilization_modes", {})
        print(f"\n  {dist.upper()}:")
        for i, n in enumerate(inj):
            a_s, c_s = aos_suc[i], cqf_suc[i]
            suc_r = (a_s - c_s) / c_s * 100 if c_s > 0 else 0
            fwd_aos = modes_aos.get("forwarding_only", [0]*len(inj))[i] if "forwarding_only" in modes_aos else 0
            fwd_cqf = modes_cqf.get("forwarding_only", [0]*len(inj))[i] if "forwarding_only" in modes_cqf else 0
            fwd_abs = fwd_aos - fwd_cqf
            qocc_aos = modes_aos.get("queue_occupied", [0]*len(inj))[i] if "queue_occupied" in modes_aos else 0
            qocc_cqf = modes_cqf.get("queue_occupied", [0]*len(inj))[i] if "queue_occupied" in modes_cqf else 0
            qocc_abs = qocc_aos - qocc_cqf
            print(f"    inj={n:>6d}: suc_gap={suc_r:>6.2f}%, fwd_gap={fwd_abs:>6.2f}pp, qocc_gap={qocc_abs:>6.2f}pp")

    # Summary: what formulas could match
    print(f"\n{'='*80}")
    print(f"  SUMMARY: Which formula matches paper's claims?")
    print(f"{'='*80}")
    print()

    # Collect all improvement values per formula
    for target_dist, target_val, target_label in [
        ("beta", 82.22, "Fig.9(b) Beta 82.22%"),
        ("poisson", 70.29, "Fig.9(b) Poisson 70.29%"),
    ]:
        group = fig910["es_cl"]
        d = group[target_dist]
        inj = group["injection_counts"]
        aos_suc = d["aos_cqf_success"]
        cqf_suc = d["cqf_success"]
        modes_aos = d.get("aos_cqf_utilization_modes", {})
        modes_cqf = d.get("cqf_utilization_modes", {})

        print(f"  Target: {target_label}")
        found = False
        for i, n in enumerate(inj):
            a_s, c_s = aos_suc[i], cqf_suc[i]
            formulas = {
                "success_count_ratio": (a_s - c_s) / c_s * 100 if c_s > 0 else 0,
            }
            for mode in ("forwarding_only", "queue_occupied", "psfp_partial_metering",
                         "psfp_metered", "arrival_offered"):
                aos_v = modes_aos.get(mode, [0]*len(inj))[i] if mode in modes_aos else 0
                cqf_v = modes_cqf.get(mode, [0]*len(inj))[i] if mode in modes_cqf else 0
                formulas[f"{mode}_ratio"] = (aos_v - cqf_v) / cqf_v * 100 if cqf_v > 0 else 0
                formulas[f"{mode}_abs_diff"] = aos_v - cqf_v

            for fname, fval in formulas.items():
                if abs(fval - target_val) < 5.0:
                    print(f"    ≈ MATCH: {fname} = {fval:.2f} at injection={n}")
                    found = True
        if not found:
            print(f"    NO MATCH within 5pp")
        print()


if __name__ == "__main__":
    if not PKL_PATH.exists():
        print(f"Error: {PKL_PATH} not found")
        sys.exit(1)
    package = load_results()
    diagnose(package)
