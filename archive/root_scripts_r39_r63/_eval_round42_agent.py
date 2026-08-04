"""Round 42 evaluation: run agent-track Fig.6/7 cases with retrained SIC models.

This script runs immediately after training completes to evaluate the 4 scenarios
against paper targets.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.fig67 import run_case


def main():
    print("=" * 72)
    print("Round 42 Evaluation: Agent-track Fig.6/7 with SIC-based GB")
    print("=" * 72)
    print()

    # Check models exist
    models_dir = Path("models")
    required = ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]
    for name in required:
        path = models_dir / f"cmappo_{name}.pt"
        if not path.exists():
            print(f"ERROR: Missing model {path}")
            sys.exit(1)
        print(f"  Found: {path} ({path.stat().st_size / 1024:.1f} KB)")
    print()

    # Run agent-track cases (1000sf, 3 runs for speed; paper uses 10 runs)
    scenarios = [
        ("beta", "light", "peak", 13.71),
        ("beta", "heavy", "peak", 100.0),
        ("poisson", "light", "overall", 8.68),
        ("poisson", "heavy", "overall", 40.13),
    ]

    print("-" * 72)
    print("Running agent-track cases (1000sf, 3 runs each)...")
    print("-" * 72)
    print(f"  {'Scenario':<20} {'Metric':<10} {'Actual':>8} {'Target':>8} {'Delta':>8} {'Status':>6}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")

    results = {}
    all_pass = True
    for dist, scen, metric, target in scenarios:
        key = f"{dist}_{scen}"
        try:
            metrics = run_case(
                distribution=dist,
                scenario=scen,
                num_subframes=1000,
                eval_runs=3,
                seed=42,
                track="agent",
                quiet=True,
            )
            value = metrics.get(metric, 0.0)
            delta = value - target
            sign = "+" if delta >= 0 else ""
            abs_delta = abs(delta)
            if abs_delta <= 5.0:
                status = "PASS"
            elif abs_delta <= 15.0:
                status = "WARN"
            else:
                status = "FAIL"
                all_pass = False
            print(f"  {key:<20} {metric:<10} {value:>7.2f}% {target:>7.2f}% {sign}{delta:>7.2f}  [{status}]")
            results[key] = {
                "metric": metric,
                "value": value,
                "target": target,
                "delta": delta,
                "status": status,
                "overall": metrics.get("overall", 0.0),
                "peak": metrics.get("peak", 0.0),
            }
        except Exception as e:
            print(f"  {key:<20} ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[key] = {"error": str(e)}
            all_pass = False

    # Compute NormL1
    if all(k in results and "delta" in results[k] for k in results):
        total_abs_err = sum(abs(r["delta"]) for r in results.values())
        total_norm_err = sum(abs(r["delta"]) / abs(r["target"]) for r in results.values() if r["target"] != 0)
        print()
        print(f"  Absolute L1 error:  {total_abs_err:.2f} pp")
        print(f"  Normalized L1:      {total_norm_err:.4f}")

    # Save results
    out_path = Path("archive/logs/_eval_round42_agent.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    print()
    if all_pass:
        print("ALL SCENARIOS WITHIN TOLERANCE")
    else:
        print("SOME SCENARIOS OUTSIDE TOLERANCE — analysis needed")


if __name__ == "__main__":
    main()
