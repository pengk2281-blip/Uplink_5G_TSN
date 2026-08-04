"""Verify current code reproduces R27 diagnostic values.

R27 diagnostic (2026-07-19 9:55) showed:
- BeL peak: 22.22%, BeH peak: 69.89%
- PoL overall: 9.60%, PoH overall: 36.67%
- NormL1: 0.2785

Current code was modified at 13:23 (after R27).
This script checks if current code still reproduces R27 values.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import reproduction.fig67 as fig67_mod


R27_REFERENCE = {
    "light_beta": {"peak": 22.22, "overall": 20.82, "metric": "peak"},
    "heavy_beta": {"peak": 69.89, "overall": 52.64, "metric": "peak"},
    "light_poisson": {"peak": 8.25, "overall": 9.60, "metric": "overall"},
    "heavy_poisson": {"peak": 38.71, "overall": 36.67, "metric": "overall"},
}


def run_current(num_subframes=1000, seed=42):
    """Run all 4 scenarios with current code, both metrics."""
    print("=" * 80)
    print("Current code verification (1000sf, agent track, deadline_satisfied)")
    print("=" * 80)

    all_results = {}
    for idx, (dist, scen) in enumerate([
        ('beta', 'light'), ('beta', 'heavy'),
        ('poisson', 'light'), ('poisson', 'heavy')
    ]):
        label = f"{dist}_{scen}"
        print(f"\n[{label}] Running {num_subframes}sf...", flush=True)
        try:
            metrics = fig67_mod.run_case(
                distribution=dist,
                scenario=scen,
                num_subframes=num_subframes,
                eval_runs=1,
                seed=seed + idx,
                fig67_assumption_profile="paper_public",
                quiet=True,
                track="agent",
                success_metric="deadline_satisfied",
            )
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
            continue

        peak = float(metrics.get("peak", 0))
        overall = float(metrics.get("overall", 0))
        r27 = R27_REFERENCE.get(label, {})

        print(f"  Current: peak={peak:.2f}%, overall={overall:.2f}%", flush=True)
        print(f"  R27:     peak={r27.get('peak', 0):.2f}%, overall={r27.get('overall', 0):.2f}%", flush=True)
        print(f"  Diff:    peak={peak - r27.get('peak', 0):+.2f}pp, overall={overall - r27.get('overall', 0):+.2f}pp", flush=True)

        all_results[label] = {
            "current_peak": peak, "current_overall": overall,
            "r27_peak": r27.get("peak", 0), "r27_overall": r27.get("overall", 0),
            "r27_metric": r27.get("metric", "peak"),
        }

    # Compute NormL1 using R27's metric selection
    print(f"\n{'=' * 80}")
    print("NormL1 comparison (using R27's metric selection)")
    print(f"{'=' * 80}")
    paper_targets = {
        "light_beta": 13.71, "heavy_beta": 100.0,
        "light_poisson": 8.68, "heavy_poisson": 40.13,
    }

    norm_l1_current = 0
    norm_l1_r27 = 0
    for label, r in all_results.items():
        target = paper_targets[label]
        metric = r["r27_metric"]
        current_val = r[f"current_{metric}"]
        r27_val = r[f"r27_{metric}"]
        norm_l1_current += abs(current_val - target) / abs(target)
        norm_l1_r27 += abs(r27_val - target) / abs(target)
        print(f"  {label}: current_{metric}={current_val:.2f}%, r27_{metric}={r27_val:.2f}%, target={target:.2f}%")

    norm_l1_current /= len(all_results)
    norm_l1_r27 /= len(all_results)
    print(f"\n  Current NormL1: {norm_l1_current:.4f}")
    print(f"  R27 NormL1:     {norm_l1_r27:.4f}")
    print(f"  Degradation:    {norm_l1_current - norm_l1_r27:+.4f}")

    return all_results, norm_l1_current


if __name__ == "__main__":
    results, nl1 = run_current(num_subframes=1000, seed=42)
    out = Path("verify_r27_current_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"results": results, "norm_l1_current": nl1}, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to {out}", flush=True)
