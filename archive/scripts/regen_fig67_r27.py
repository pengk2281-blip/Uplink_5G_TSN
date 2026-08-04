"""Regenerate Fig.6/7 with current best configuration (R27).

R27 config:
- track: agent
- success_metric: deadline_satisfied (matching paper Eq.17 N_suc)
- per-flow RTT (Round 7, Round 30 revert keeps this)
- NON-SIC GB (Round 20)
- single polling T_retrans=1 (Round 29)
- paper_dynamic_repetition action space

The current pkl fig6_7 data is STALE (from old run before Round 20/27/29 fixes).
This script regenerates fig6_7 with the correct config and saves to a new pkl.
"""
import pickle
import sys
import json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import reproduction.fig67 as fig67_mod


def run_r27_fig67(num_subframes=1000, seed=42):
    """Run all 4 scenarios with R27 best config."""
    paper_targets = {
        ('beta', 'light'): 13.71,
        ('beta', 'heavy'): 100.0,
        ('poisson', 'light'): 8.68,
        ('poisson', 'heavy'): 40.13,
    }

    results = {}
    norm_l1_sum = 0.0
    norm_l1_count = 0

    print("=" * 80)
    print("Regenerating Fig.6/7 with R27 config (agent + deadline_satisfied)")
    print("=" * 80)

    for idx, (dist, scen) in enumerate([
        ('beta', 'light'), ('poisson', 'light'),
        ('beta', 'heavy'), ('poisson', 'heavy')
    ]):
        label = f"{dist[:3]}_{scen[:3]}"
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

        target = paper_targets[(dist, scen)]
        # Get peak improvement
        peak_imp = float(metrics.get("peak_improvement", metrics.get("imp_peak", 0.0)))
        overall_imp = float(metrics.get("overall_improvement", 0.0))

        diff = peak_imp - target
        norm_err = abs(diff) / abs(target) if target else abs(diff)

        print(f"  {label}: peak_imp={peak_imp:.2f}%, overall_imp={overall_imp:.2f}%", flush=True)
        print(f"         target={target:.2f}%, diff={diff:+.2f}pp, norm_err={norm_err:.4f}", flush=True)

        results[label] = {
            "dist": dist, "scen": scen,
            "peak_imp": peak_imp, "overall_imp": overall_imp,
            "target": target, "diff_pp": diff, "norm_err": norm_err,
            "raw_metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
        }

        if target > 0:
            norm_l1_sum += norm_err
            norm_l1_count += 1

    norm_l1 = norm_l1_sum / norm_l1_count if norm_l1_count else 0.0
    print(f"\n{'=' * 80}")
    print(f"R27 NormL1 = {norm_l1:.4f}")
    print(f"{'=' * 80}")

    # Compare with stale pkl values
    print(f"\n=== Comparison with stale pkl data ===")
    print(f"{'Scenario':<12} {'R27_new':>10} {'pkl_old':>10} {'paper':>10}")
    print("-" * 45)
    pkl_old = {"bet_lig": 16.71, "bet_hea": 27.55, "poi_lig": 8.13, "poi_hea": 19.10}
    for label, r in results.items():
        old = pkl_old.get(label, 0)
        print(f"{label:<12} {r['peak_imp']:>9.2f}% {old:>9.2f}% {r['target']:>9.2f}%")

    return results, norm_l1


if __name__ == "__main__":
    results, norm_l1 = run_r27_fig67(num_subframes=1000, seed=42)

    out = Path("regen_fig67_r27_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "config": "R27: agent + deadline_satisfied + per-flow RTT + NON-SIC GB + single polling",
            "norm_l1": norm_l1,
            "results": results,
        }, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to {out}", flush=True)
