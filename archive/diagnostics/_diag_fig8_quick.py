"""Quick diagnostic: run Fig.8 Heavy Poisson with current code (Round 19 fix).

Uses the ACTUAL Fig.8 simulation path (run_fig8_schemes) to measure
the current GB-enhanced vs MCG-no-GB improvement.
"""
import numpy as np
from generate_paper_figures_v2 import run_fig8_schemes, FIG8_SCHEMES

np.random.seed(42)

print("=" * 80)
print("Fig.8 Diagnostic — Heavy Poisson (Round 19 fix active)")
print("Paper target: up to 24.02%")
print("=" * 80)

result = run_fig8_schemes(
    distribution="poisson",
    scenario="heavy",
    num_subframes=500,
    num_runs=1,
    track="agent",
    models_dir="models",
)

print("\nScheme results (Heavy Poisson, 500 subframes):")
for scheme_id, label, access_key, scheduler, _, _ in FIG8_SCHEMES:
    counts = result.get(scheme_id, [0])
    print(f"  {label:<20} ({scheme_id}): {counts[0]}")

# Calculate improvement: Proposed vs MCG (same scheduler)
print("\n--- Improvement Analysis ---")
for sched_label, sched in [("CQF", "cqf"), ("AoS+CQF", "aos_cqf")]:
    mcg_key = f"mcg_{sched}"
    prop_key = f"proposed_{sched}"
    mcg_val = result.get(mcg_key, [0])[0]
    prop_val = result.get(prop_key, [0])[0]
    if mcg_val > 0:
        improv = (prop_val - mcg_val) / mcg_val * 100
        print(f"  {sched_label}: Proposed vs MCG = {prop_val} vs {mcg_val} → {improv:+.1f}%")

print(f"\nPaper target: up to +24.02% (Poisson-emphasized)")
