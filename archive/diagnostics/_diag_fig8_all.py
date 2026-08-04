"""Test all 4 scenarios with current code to find which gives max improvement."""
import numpy as np
from generate_paper_figures_v2 import run_fig8_schemes, FIG8_SCHEMES

np.random.seed(42)

print("=" * 80)
print("Fig.8 All Scenarios Diagnostic (Round 19 fix active)")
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
    print(f"\n--- {label} ---")
    np.random.seed(42)
    result = run_fig8_schemes(
        distribution=dist,
        scenario=scen,
        num_subframes=500,
        num_runs=1,
        track="agent",
        models_dir="models",
    )
    mcg_cqf = result.get("mcg_cqf", [0])[0]
    prop_cqf = result.get("proposed_cqf", [0])[0]
    mcg_aos = result.get("mcg_aos_cqf", [0])[0]
    prop_aos = result.get("proposed_aos_cqf", [0])[0]

    improv_cqf = (prop_cqf - mcg_cqf) / mcg_cqf * 100 if mcg_cqf > 0 else 0
    improv_aos = (prop_aos - mcg_aos) / mcg_aos * 100 if mcg_aos > 0 else 0

    results[label] = {
        'mcg_cqf': mcg_cqf, 'prop_cqf': prop_cqf, 'improv_cqf': improv_cqf,
        'mcg_aos': mcg_aos, 'prop_aos': prop_aos, 'improv_aos': improv_aos,
    }
    print(f"  CQF:     MCG={mcg_cqf}, Proposed={prop_cqf}, Improvement={improv_cqf:+.1f}%")
    print(f"  AoS+CQF: MCG={mcg_aos}, Proposed={prop_aos}, Improvement={improv_aos:+.1f}%")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"{'Scenario':<20} | {'CQF Improv':>12} | {'AoS+CQF Improv':>16}")
print("-" * 55)
for label, r in results.items():
    print(f"{label:<20} | {r['improv_cqf']:>+12.1f}% | {r['improv_aos']:>+16.1f}%")
print(f"\nPaper: 'up to 24.02%, especially with Poisson'")
