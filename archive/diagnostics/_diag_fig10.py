"""Diagnose Fig.10 results: print actual curves and compare with paper expectations."""
import pickle
import numpy as np

d = pickle.load(open('results/paper_figures_results.pkl', 'rb'))
fig910 = d.get('fig9_10', {})

print("=" * 80)
print("FIG 10 DATA INSPECTION")
print("=" * 80)
print(f"Available keys: {list(fig910.keys())}")

for scenario_key in ['cl_la', 'es_cl']:
    if scenario_key not in fig910:
        continue
    sc = fig910[scenario_key]
    print(f"\n--- Scenario: {scenario_key} ---")
    print(f"  Keys: {list(sc.keys())}")
    if 'injection_counts' in sc:
        print(f"  Injection counts: {sc['injection_counts']}")
    for dist in ['beta', 'poisson']:
        if dist not in sc:
            continue
        d_data = sc[dist]
        print(f"\n  Distribution: {dist}")
        print(f"    Keys: {list(d_data.keys()) if isinstance(d_data, dict) else type(d_data)}")
        if isinstance(d_data, dict):
            for k, v in d_data.items():
                if isinstance(v, dict):
                    print(f"    {k}: subkeys={list(v.keys())}")
                    for sk, sv in v.items():
                        if isinstance(sv, list) and len(sv) <= 15:
                            arr = np.array(sv, dtype=float)
                            print(f"      {sk}: {arr}")
                        elif isinstance(sv, list):
                            arr = np.array(sv, dtype=float)
                            print(f"      {sk}: len={len(sv)}, range=[{arr.min():.3f}, {arr.max():.3f}], first5={arr[:5]}, last5={arr[-5:]}")
                        else:
                            print(f"      {sk}: {sv}")
                elif isinstance(v, list):
                    arr = np.array(v, dtype=float)
                    if len(arr) <= 15:
                        print(f"    {k}: {arr}")
                    else:
                        print(f"    {k}: len={len(v)}, range=[{arr.min():.3f}, {arr.max():.3f}], first5={arr[:5]}, last5={arr[-5:]}")
                else:
                    print(f"    {k}: {v}")
