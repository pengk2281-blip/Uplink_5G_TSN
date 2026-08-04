"""Audit Fig.10 results: check utilization and latency across all injection counts."""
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

print("=" * 80)
print("Fig.10 Audit: Utilization and Latency across all injection counts")
print("=" * 80)

for group_name in ("cl_la", "es_cl"):
    if group_name not in fig910:
        continue
    group = fig910[group_name]
    counts = group["injection_counts"]
    print(f"\n{'='*80}")
    print(f"Scenario: {group_name}")
    print(f"{'='*80}")
    for dist in ("beta", "poisson"):
        d = group[dist]
        print(f"\n  Distribution: {dist}")
        print(f"  {'Count':>8} | {'CQF_lat':>8} {'AoS_lat':>8} {'lat_ratio':>9} | {'CQF_util':>9} {'AoS_util':>9} {'util_ratio':>10} | {'CQF_succ':>9} {'AoS_succ':>9}")
        print(f"  {'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*10}-+-{'-'*9}-+-{'-'*9}")
        for i, count in enumerate(counts):
            cqf_lat = d["cqf_latency"][i]
            aos_lat = d["aos_cqf_latency"][i]
            lat_ratio = aos_lat / cqf_lat if cqf_lat > 0 else 0

            # Try success_resource mode, fall back to default utilization
            try:
                cqf_util = d["cqf_utilization_modes"]["success_resource"][i]
                aos_util = d["aos_cqf_utilization_modes"]["success_resource"][i]
            except (KeyError, IndexError):
                cqf_util = d["cqf_utilization"][i]
                aos_util = d["aos_cqf_utilization"][i]

            util_ratio = aos_util / cqf_util if cqf_util > 0 else 0

            cqf_succ = d["cqf_success"][i]
            aos_succ = d["aos_cqf_success"][i]

            print(f"  {count:>8} | {cqf_lat:>8.0f} {aos_lat:>8.0f} {lat_ratio:>9.3f} | {cqf_util:>9.1f} {aos_util:>9.1f} {util_ratio:>10.3f} | {cqf_succ:>9.0f} {aos_succ:>9.0f}")

# Also check all utilization modes at peak load
print(f"\n{'='*80}")
print("All utilization modes at peak load (60k)")
print(f"{'='*80}")
for group_name in ("cl_la", "es_cl"):
    if group_name not in fig910:
        continue
    group = fig910[group_name]
    print(f"\n  {group_name}:")
    for dist in ("beta", "poisson"):
        d = group[dist]
        print(f"    {dist}:")
        for mode in ("forwarding_only", "forwarding_resource", "success_resource", "queue_occupied"):
            try:
                cqf = d["cqf_utilization_modes"][mode][-1]
                aos = d["aos_cqf_utilization_modes"][mode][-1]
                ratio = aos / cqf if cqf > 0 else 0
                print(f"      {mode:>22}: CQF={cqf:>6.1f}%  AoS={aos:>6.1f}%  ratio={ratio:.3f}")
            except (KeyError, IndexError):
                print(f"      {mode:>22}: N/A")
