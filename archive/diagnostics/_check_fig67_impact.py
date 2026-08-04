"""Quick check: Fig.6/7 impact from NON-SIC GB fix."""
import numpy as np
from generate_paper_figures_v2 import run_5g_for_figure

np.random.seed(42)

print("=" * 80)
print("Fig.6/7 Impact Check — NON-SIC GB fix")
print("Paper: 'up to 8.68%' (Light) improvement for GB-enhanced vs MCG")
print("=" * 80)

# Test Light scenario (paper specifies 8.68% for Light)
for dist in ["beta", "poisson"]:
    for scen in ["light", "heavy"]:
        label = f"{scen} {dist}"
        print(f"\n--- {label} ---")
        np.random.seed(42)
        try:
            result = run_5g_for_figure(
                distribution=dist,
                scenario=scen,
                num_subframes=1000,
                num_runs=1,
                track="agent",
                models_dir="models",
            )
            gb = float(result.get("gb_enhanced", 0) or 0)
            mcg = float(result.get("mcg_no_gb", 0) or 0)
            scg = float(result.get("scg", 0) or 0)
            improv = (gb - mcg) / mcg * 100 if mcg > 0 else 0
            print(f"  GB-enhanced={gb:.0f}, MCG-no-GB={mcg:.0f}, SCG={scg:.0f}")
            print(f"  GB vs MCG: {improv:+.1f}%, GB vs SCG: {(gb-scg)/scg*100 if scg>0 else 0:+.1f}%")
        except Exception as e:
            print(f"  Error: {e}")

print("\n" + "=" * 80)
print("Paper Fig.6/7 targets:")
print("  Light: up to 8.68% (GB-enhanced vs MCG-no-GB)")
print("  Heavy: up to 12.97% (GB-enhanced vs SCG)")
print("=" * 80)
