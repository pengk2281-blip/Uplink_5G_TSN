"""Verify Fig.10 data with new psfp_metered utilization mode."""
import sys
import pickle
sys.path.insert(0, '.')

PKL_PATH = "results/paper_figures_results.pkl"

with open(PKL_PATH, "rb") as f:
    package = pickle.load(f)

tsn_data = package.get("fig9_10", {})
print("Fig.10 verification with psfp_metered mode")
print("Paper expectation: c,d both DECREASING trend")
print()

for group_name in ["cl_la", "es_cl"]:
    d = tsn_data.get(group_name, {})
    x = d.get("injection_counts", [])
    print(f"\n=== {group_name} ===")
    print(f"Injection counts: {x}")
    print()

    for dist in ["beta", "poisson"]:
        dd = d.get(dist, {})
        print(f"  --- {dist} ---")
        # Latency
        aos_lat = dd.get("aos_cqf_latency", [])
        cqf_lat = dd.get("cqf_latency", [])
        print(f"  Latency (us):")
        print(f"    AoS: {['%.0f' % v for v in aos_lat]}")
        print(f"    CQF: {['%.0f' % v for v in cqf_lat]}")

        # Utilization modes
        modes_aos = dd.get("aos_cqf_utilization_modes", {})
        modes_cqf = dd.get("cqf_utilization_modes", {})

        # Show all modes for verification
        for mode in ["psfp_metered", "arrival_offered", "forwarding_only", "success_resource"]:
            aos_v = modes_aos.get(mode, [])
            cqf_v = modes_cqf.get(mode, [])
            if aos_v or cqf_v:
                print(f"  {mode}:")
                print(f"    AoS: {['%.2f' % v for v in aos_v]}")
                print(f"    CQF: {['%.2f' % v for v in cqf_v]}")
                # Trend check
                if len(aos_v) >= 2:
                    trend_aos = "DECREASING" if aos_v[-1] < aos_v[0] else "INCREASING"
                    trend_cqf = "DECREASING" if cqf_v[-1] < cqf_v[0] else "INCREASING"
                    print(f"    Trend: AoS={trend_aos}, CQF={trend_cqf}")
        print()

# Also show improvement ratios for es_cl with psfp_metered
print("\n=== es_cl improvement (psfp_metered) ===")
d = tsn_data.get("es_cl", {})
x = d.get("injection_counts", [])
for dist in ["beta", "poisson"]:
    dd = d.get(dist, {})
    modes_aos = dd.get("aos_cqf_utilization_modes", {})
    modes_cqf = dd.get("cqf_utilization_modes", {})
    aos_v = modes_aos.get("psfp_metered", [])
    cqf_v = modes_cqf.get("psfp_metered", [])
    print(f"\n  {dist}:")
    for i, n in enumerate(x):
        if i < len(aos_v) and i < len(cqf_v) and cqf_v[i] > 0:
            imp = (aos_v[i] / cqf_v[i] - 1) * 100
            print(f"    {n:>6} flows: AoS={aos_v[i]:.2f}%, CQF={cqf_v[i]:.2f}%, improvement={imp:.1f}%")
