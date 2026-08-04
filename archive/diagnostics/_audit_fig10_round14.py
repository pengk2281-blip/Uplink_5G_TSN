"""Round 14 comprehensive audit: all 4 Fig.10 subplots vs paper expectations."""
import pickle
import numpy as np
from pathlib import Path

results_path = Path("results/paper_figures_results.pkl")
with open(results_path, "rb") as f:
    package = pickle.load(f)

fig910 = package.get("fig9_10")
if fig910 is None:
    print("No Fig.9/10 data found")
    exit()

print("=" * 100)
print("Round 14 Comprehensive Audit: Fig.9/10 Subplot-by-Subplot vs Paper")
print("=" * 100)

# Paper expectations:
# Fig.9(a) cl_la: "nearly the same" success count
# Fig.9(b) es_cl: +82.22% Beta, +70.29% Poisson success gain
# Fig.10(a) cl_la latency: "nearly identical"
# Fig.10(b) es_cl latency: "can decrease"
# Fig.10(c) cl_la utilization: "almost the same"
# Fig.10(d) es_cl utilization: "up to 50%"

print("\n" + "=" * 100)
print("SUBPLOT (a): cl_la LATENCY — Paper: 'nearly identical' (ratio should be ~1.00)")
print("=" * 100)
print(f"{'Count':>6} | {'Beta_CQF':>8} {'Beta_AoS':>8} {'Beta_r':>7} | {'Pois_CQF':>8} {'Pois_AoS':>8} {'Pois_r':>7}")
print("-" * 70)
for i, count in enumerate(fig910["cl_la"]["injection_counts"]):
    b_cqf = fig910["cl_la"]["beta"]["cqf_latency"][i]
    b_aos = fig910["cl_la"]["beta"]["aos_cqf_latency"][i]
    p_cqf = fig910["cl_la"]["poisson"]["cqf_latency"][i]
    p_aos = fig910["cl_la"]["poisson"]["aos_cqf_latency"][i]
    b_r = b_aos / b_cqf if b_cqf > 0 else 0
    p_r = p_aos / p_cqf if p_cqf > 0 else 0
    print(f"{count:>6} | {b_cqf:>8.0f} {b_aos:>8.0f} {b_r:>7.3f} | {p_cqf:>8.0f} {p_aos:>8.0f} {p_r:>7.3f}")

print("\n" + "=" * 100)
print("SUBPLOT (b): es_cl LATENCY — Paper: 'can decrease' (AoS < CQF, ratio < 1.00)")
print("=" * 100)
print(f"{'Count':>6} | {'Beta_CQF':>8} {'Beta_AoS':>8} {'Beta_r':>7} | {'Pois_CQF':>8} {'Pois_AoS':>8} {'Pois_r':>7}")
print("-" * 70)
for i, count in enumerate(fig910["es_cl"]["injection_counts"]):
    b_cqf = fig910["es_cl"]["beta"]["cqf_latency"][i]
    b_aos = fig910["es_cl"]["beta"]["aos_cqf_latency"][i]
    p_cqf = fig910["es_cl"]["poisson"]["cqf_latency"][i]
    p_aos = fig910["es_cl"]["poisson"]["aos_cqf_latency"][i]
    b_r = b_aos / b_cqf if b_cqf > 0 else 0
    p_r = p_aos / p_cqf if p_cqf > 0 else 0
    print(f"{count:>6} | {b_cqf:>8.0f} {b_aos:>8.0f} {b_r:>7.3f} | {p_cqf:>8.0f} {p_aos:>8.0f} {p_r:>7.3f}")

print("\n" + "=" * 100)
print("SUBPLOT (c): cl_la UTILIZATION (forwarding_only) — Paper: 'almost the same' (ratio ~1.00)")
print("=" * 100)
print(f"{'Count':>6} | {'Beta_CQF':>8} {'Beta_AoS':>8} {'Beta_r':>7} | {'Pois_CQF':>8} {'Pois_AoS':>8} {'Pois_r':>7}")
print("-" * 70)
for i, count in enumerate(fig910["cl_la"]["injection_counts"]):
    b_cqf = fig910["cl_la"]["beta"]["cqf_utilization_modes"]["forwarding_only"][i]
    b_aos = fig910["cl_la"]["beta"]["aos_cqf_utilization_modes"]["forwarding_only"][i]
    p_cqf = fig910["cl_la"]["poisson"]["cqf_utilization_modes"]["forwarding_only"][i]
    p_aos = fig910["cl_la"]["poisson"]["aos_cqf_utilization_modes"]["forwarding_only"][i]
    b_r = b_aos / b_cqf if b_cqf > 0 else 0
    p_r = p_aos / p_cqf if p_cqf > 0 else 0
    print(f"{count:>6} | {b_cqf:>7.1f}% {b_aos:>7.1f}% {b_r:>7.3f} | {p_cqf:>7.1f}% {p_aos:>7.1f}% {p_r:>7.3f}")

print("\n" + "=" * 100)
print("SUBPLOT (d): es_cl UTILIZATION (forwarding_only) — Paper: 'up to 50%' (max ratio ~1.50)")
print("=" * 100)
print(f"{'Count':>6} | {'Beta_CQF':>8} {'Beta_AoS':>8} {'Beta_r':>7} | {'Pois_CQF':>8} {'Pois_AoS':>8} {'Pois_r':>7}")
print("-" * 70)
for i, count in enumerate(fig910["es_cl"]["injection_counts"]):
    b_cqf = fig910["es_cl"]["beta"]["cqf_utilization_modes"]["forwarding_only"][i]
    b_aos = fig910["es_cl"]["beta"]["aos_cqf_utilization_modes"]["forwarding_only"][i]
    p_cqf = fig910["es_cl"]["poisson"]["cqf_utilization_modes"]["forwarding_only"][i]
    p_aos = fig910["es_cl"]["poisson"]["aos_cqf_utilization_modes"]["forwarding_only"][i]
    b_r = b_aos / b_cqf if b_cqf > 0 else 0
    p_r = p_aos / p_cqf if p_cqf > 0 else 0
    print(f"{count:>6} | {b_cqf:>7.1f}% {b_aos:>7.1f}% {b_r:>7.3f} | {p_cqf:>7.1f}% {p_aos:>7.1f}% {p_r:>7.3f}")

print("\n" + "=" * 100)
print("FIG.9 SUCCESS COUNT CHECK")
print("=" * 100)
print("\n--- Fig.9(a) cl_la: Paper says 'nearly the same' (ratio should be ~1.00) ---")
print(f"{'Count':>6} | {'Beta_CQF':>8} {'Beta_AoS':>8} {'Beta_r':>7} | {'Pois_CQF':>8} {'Pois_AoS':>8} {'Pois_r':>7}")
print("-" * 70)
for i, count in enumerate(fig910["cl_la"]["injection_counts"]):
    b_cqf = fig910["cl_la"]["beta"]["cqf_success"][i]
    b_aos = fig910["cl_la"]["beta"]["aos_cqf_success"][i]
    p_cqf = fig910["cl_la"]["poisson"]["cqf_success"][i]
    p_aos = fig910["cl_la"]["poisson"]["aos_cqf_success"][i]
    b_r = b_aos / b_cqf if b_cqf > 0 else 0
    p_r = p_aos / p_cqf if p_cqf > 0 else 0
    print(f"{count:>6} | {b_cqf:>8.0f} {b_aos:>8.0f} {b_r:>7.3f} | {p_cqf:>8.0f} {p_aos:>8.0f} {p_r:>7.3f}")

print("\n--- Fig.9(b) es_cl: Paper says +82.22% Beta, +70.29% Poisson ---")
print(f"{'Count':>6} | {'Beta_CQF':>8} {'Beta_AoS':>8} {'Beta_%':>7} | {'Pois_CQF':>8} {'Pois_AoS':>8} {'Pois_%':>7}")
print("-" * 70)
for i, count in enumerate(fig910["es_cl"]["injection_counts"]):
    b_cqf = fig910["es_cl"]["beta"]["cqf_success"][i]
    b_aos = fig910["es_cl"]["beta"]["aos_cqf_success"][i]
    p_cqf = fig910["es_cl"]["poisson"]["cqf_success"][i]
    p_aos = fig910["es_cl"]["poisson"]["aos_cqf_success"][i]
    b_pct = (b_aos - b_cqf) / b_cqf * 100 if b_cqf > 0 else 0
    p_pct = (p_aos - p_cqf) / p_cqf * 100 if p_cqf > 0 else 0
    print(f"{count:>6} | {b_cqf:>8.0f} {b_aos:>8.0f} {b_pct:>+6.1f}% | {p_cqf:>8.0f} {p_aos:>8.0f} {p_pct:>+6.1f}%")

# Final summary
print("\n" + "=" * 100)
print("SUMMARY vs PAPER EXPECTATIONS")
print("=" * 100)
# Beta success gain: average of last 3 data points (high load) per paper
b_gains = []
p_gains = []
for i in range(len(fig910["es_cl"]["injection_counts"])):
    b_cqf = fig910["es_cl"]["beta"]["cqf_success"][i]
    b_aos = fig910["es_cl"]["beta"]["aos_cqf_success"][i]
    p_cqf = fig910["es_cl"]["poisson"]["cqf_success"][i]
    p_aos = fig910["es_cl"]["poisson"]["aos_cqf_success"][i]
    if b_cqf > 0:
        b_gains.append((b_aos - b_cqf) / b_cqf * 100)
    if p_cqf > 0:
        p_gains.append((p_aos - p_cqf) / p_cqf * 100)

print(f"Beta success gain (peak): {max(b_gains):+.1f}%  (paper: +82.22%)")
print(f"Poisson success gain (peak): {max(p_gains):+.1f}%  (paper: +70.29%)")

# Utilization ratio (forwarding_only) - max should be ~1.50
b_util_ratios = []
p_util_ratios = []
for i in range(len(fig910["es_cl"]["injection_counts"])):
    b_cqf = fig910["es_cl"]["beta"]["cqf_utilization_modes"]["forwarding_only"][i]
    b_aos = fig910["es_cl"]["beta"]["aos_cqf_utilization_modes"]["forwarding_only"][i]
    p_cqf = fig910["es_cl"]["poisson"]["cqf_utilization_modes"]["forwarding_only"][i]
    p_aos = fig910["es_cl"]["poisson"]["aos_cqf_utilization_modes"]["forwarding_only"][i]
    if b_cqf > 0:
        b_util_ratios.append(b_aos / b_cqf)
    if p_cqf > 0:
        p_util_ratios.append(p_aos / p_cqf)

print(f"es_cl Beta utilization ratio (max): {max(b_util_ratios):.3f}  (paper: ~1.50 = +50%)")
print(f"es_cl Poisson utilization ratio (max): {max(p_util_ratios):.3f}  (paper: ~1.50 = +50%)")

# cl_la ratios should be ~1.00
cl_b_lat_r = fig910["cl_la"]["beta"]["aos_cqf_latency"][-1] / fig910["cl_la"]["beta"]["cqf_latency"][-1]
cl_p_lat_r = fig910["cl_la"]["poisson"]["aos_cqf_latency"][-1] / fig910["cl_la"]["poisson"]["cqf_latency"][-1]
cl_b_util_r = fig910["cl_la"]["beta"]["aos_cqf_utilization_modes"]["forwarding_only"][-1] / fig910["cl_la"]["beta"]["cqf_utilization_modes"]["forwarding_only"][-1]
cl_p_util_r = fig910["cl_la"]["poisson"]["aos_cqf_utilization_modes"]["forwarding_only"][-1] / fig910["cl_la"]["poisson"]["cqf_utilization_modes"]["forwarding_only"][-1]
print(f"cl_la Beta latency ratio (60k): {cl_b_lat_r:.3f}  (paper: ~1.00 'nearly identical')")
print(f"cl_la Poisson latency ratio (60k): {cl_p_lat_r:.3f}  (paper: ~1.00 'nearly identical')")
print(f"cl_la Beta utilization ratio (60k): {cl_b_util_r:.3f}  (paper: ~1.00 'almost the same')")
print(f"cl_la Poisson utilization ratio (60k): {cl_p_util_r:.3f}  (paper: ~1.00 'almost the same')")
