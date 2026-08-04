"""Final validation: 1000 subframes (paper standard) with NON-SIC GB fix."""
import numpy as np
from generate_paper_figures_v2 import run_fig8_schemes, FIG8_SCHEMES

np.random.seed(42)

print("=" * 80)
print("Fig.8 Final Validation — 1000 subframes (NON-SIC GB fix)")
print("Paper: 'up to 24.02%, especially with Poisson'")
print("=" * 80)

scenarios = [
    ("beta", "light", "Light Beta"),
    ("poisson", "light", "Light Poisson"),
    ("beta", "heavy", "Heavy Beta"),
    ("poisson", "heavy", "Heavy Poisson"),
]

results = {}
for dist, scen, label in scenarios:
    print(f"\n--- {label} (1000 subframes) ---")
    np.random.seed(42)
    result = run_fig8_schemes(
        distribution=dist,
        scenario=scen,
        num_subframes=1000,
        num_runs=1,
        track="agent",
        models_dir="models",
    )
    mcg_cqf = result.get("mcg_cqf", [0])[0]
    prop_cqf = result.get("proposed_cqf", [0])[0]
    improv_cqf = (prop_cqf - mcg_cqf) / mcg_cqf * 100 if mcg_cqf > 0 else 0
    results[label] = {'mcg': mcg_cqf, 'prop': prop_cqf, 'improv': improv_cqf}
    print(f"  MCG={mcg_cqf}, Proposed={prop_cqf}, Improvement={improv_cqf:+.1f}%")

print("\n" + "=" * 80)
print("FINAL SUMMARY (1000 subframes)")
print("=" * 80)
print(f"{'Scenario':<20} | {'MCG':>8} | {'Proposed':>10} | {'Improvement':>12}")
print("-" * 58)
for label, r in results.items():
    print(f"{label:<20} | {r['mcg']:>8.0f} | {r['prop']:>10.0f} | {r['improv']:>+12.1f}%")

max_improv = max(r['improv'] for r in results.values())
print(f"\nMax improvement: {max_improv:+.1f}% (paper: up to 24.02%)")
print(f"Match: {'YES' if abs(max_improv - 24.02) < 2.0 else 'NO'}")
