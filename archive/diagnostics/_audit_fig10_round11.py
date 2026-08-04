"""Round 11 deep audit: verify AoS gate perfection and latency definition."""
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

print("=" * 90)
print("Round 11 Deep Audit: Fig.10 Subplot-by-Subplot Analysis")
print("=" * 90)

# Check AoS gate perfection (forwarding_only = success/injected)
print("\n--- AoS Gate Perfection Check (forwarding_only = success/injected) ---")
print(f"{'Scenario':>8} {'Dist':>8} {'Count':>8} | {'CQF_fwd_only':>12} {'AoS_fwd_only':>12} | {'CQF_inj':>8} {'AoS_inj':>8} {'CQF_suc':>8} {'AoS_suc':>8}")
print("-" * 100)
for group_name in ("cl_la", "es_cl"):
    if group_name not in fig910:
        continue
    group = fig910[group_name]
    counts = group["injection_counts"]
    for dist in ("beta", "poisson"):
        d = group[dist]
        for i, count in enumerate(counts):
            cqf_succ = d["cqf_success"][i]
            aos_succ = d["aos_cqf_success"][i]
            # forwarding_only = success/injected
            cqf_fwd = d["cqf_utilization_modes"]["forwarding_only"][i]
            aos_fwd = d["aos_cqf_utilization_modes"]["forwarding_only"][i]
            # Derive injected from success/forwarding_only
            cqf_inj = cqf_succ / (cqf_fwd / 100) if cqf_fwd > 0 else 0
            aos_inj = aos_succ / (aos_fwd / 100) if aos_fwd > 0 else 0
            if count in (5000, 30000, 60000):
                print(f"{group_name:>8} {dist:>8} {count:>8} | {cqf_fwd:>11.1f}% {aos_fwd:>11.1f}% | {cqf_inj:>8.0f} {aos_inj:>8.0f} {cqf_succ:>8.0f} {aos_succ:>8.0f}")

# Check utilization ratio trend
print("\n--- Utilization Ratio Trend (success_resource) ---")
print(f"{'Scenario':>8} {'Dist':>8} | {'5k':>6} {'10k':>6} {'20k':>6} {'30k':>6} {'40k':>6} {'50k':>6} {'60k':>6}")
print("-" * 70)
for group_name in ("cl_la", "es_cl"):
    if group_name not in fig910:
        continue
    group = fig910[group_name]
    for dist in ("beta", "poisson"):
        d = group[dist]
        ratios = []
        for i in range(len(group["injection_counts"])):
            cqf = d["cqf_utilization_modes"]["success_resource"][i]
            aos = d["aos_cqf_utilization_modes"]["success_resource"][i]
            r = aos / cqf if cqf > 0 else 0
            ratios.append(r)
        print(f"{group_name:>8} {dist:>8} | " + " ".join(f"{r:>6.3f}" for r in ratios))

# Check latency trend
print("\n--- Latency Trend (us) ---")
print(f"{'Scenario':>8} {'Dist':>8} | {'5k_CQF':>7} {'5k_AoS':>7} {'5k_r':>6} | {'60k_CQF':>8} {'60k_AoS':>8} {'60k_r':>6}")
print("-" * 75)
for group_name in ("cl_la", "es_cl"):
    if group_name not in fig910:
        continue
    group = fig910[group_name]
    for dist in ("beta", "poisson"):
        d = group[dist]
        cqf_5k = d["cqf_latency"][0]
        aos_5k = d["aos_cqf_latency"][0]
        r_5k = aos_5k / cqf_5k if cqf_5k > 0 else 0
        cqf_60k = d["cqf_latency"][-1]
        aos_60k = d["aos_cqf_latency"][-1]
        r_60k = aos_60k / cqf_60k if cqf_60k > 0 else 0
        print(f"{group_name:>8} {dist:>8} | {cqf_5k:>7.0f} {aos_5k:>7.0f} {r_5k:>6.3f} | {cqf_60k:>8.0f} {aos_60k:>8.0f} {r_60k:>6.3f}")

# Check CQF success monotonicity
print("\n--- CQF Success Monotonicity ---")
for group_name in ("cl_la", "es_cl"):
    if group_name not in fig910:
        continue
    group = fig910[group_name]
    for dist in ("beta", "poisson"):
        d = group[dist]
        succ = d["cqf_success"]
        peak_idx = np.argmax(succ)
        peak_count = group["injection_counts"][peak_idx]
        is_monotonic = all(succ[i] <= succ[i+1] + 1 for i in range(len(succ)-1))
        status = "MONOTONIC" if is_monotonic else f"PEAK@{peak_count}k then DECREASE"
        print(f"  {group_name} {dist}: CQF success {succ[0]:.0f} -> {succ[-1]:.0f} (peak {succ[peak_idx]:.0f}@{peak_count}k) [{status}]")
