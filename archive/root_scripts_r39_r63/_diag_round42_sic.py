"""Round 42 diagnostic: verify SIC behavior and collision patterns (static track).

Paper-faithful checks:
1. Paper L1951-1955: "And in each stage, the BS decodes with SIC decoding"
2. Paper L2150-2154: "collisions, which are more common in the Poisson distribution scenario"

Runs static-track Fig.6/7 cases (no agent) to isolate SIC behavior.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.fig67 import run_case


def main():
    print("=" * 72)
    print("Round 42 Diagnostic: SIC behavior (static track, 300sf, 2 runs)")
    print("=" * 72)
    print()
    print("Paper claims:")
    print("  L1951-1955: SIC decoding in BOTH GF and GB stages")
    print("  L2150-2154: collisions more common in Poisson distribution")
    print()

    # Verify SIC implementation
    print("-" * 72)
    print("Verifying SIC implementation in GB path...")
    print("-" * 72)
    import inspect
    from mcg_gf_noma_v3 import GBEnhancedMCGGFNOMA
    src = inspect.getsource(GBEnhancedMCGGFNOMA._process_gb_retransmission_shared)
    has_sic = "sorted_group = sorted" in src and "decoded_power += received_power" in src
    has_break = "break" in src
    print(f"  SIC ordered decoding: {'YES' if has_sic else 'NO'}")
    print(f"  SIC break on failure:  {'YES' if has_break else 'NO'}")
    print()

    # Run static-track cases (isolates SIC from agent policy)
    scenarios = [
        ("beta", "light", "peak", 13.71),
        ("beta", "heavy", "peak", 100.0),
        ("poisson", "light", "overall", 8.68),
        ("poisson", "heavy", "overall", 40.13),
    ]

    print("-" * 72)
    print("Running static-track cases (300sf, 2 runs each)...")
    print("-" * 72)
    print(f"  {'Scenario':<20} {'Metric':<10} {'Actual':>8} {'Target':>8} {'Delta':>8}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8}")

    results = {}
    for dist, scen, metric, target in scenarios:
        key = f"{dist}_{scen}"
        try:
            metrics = run_case(
                distribution=dist,
                scenario=scen,
                num_subframes=300,
                eval_runs=2,
                seed=42,
                track="static",
                quiet=True,
            )
            value = metrics.get(metric, 0.0)
            delta = value - target
            sign = "+" if delta >= 0 else ""
            print(f"  {key:<20} {metric:<10} {value:>7.2f}% {target:>7.2f}% {sign}{delta:>7.2f}")
            results[key] = {
                "metric": metric,
                "value": value,
                "target": target,
                "delta": delta,
                "overall": metrics.get("overall", 0.0),
                "peak": metrics.get("peak", 0.0),
            }
        except Exception as e:
            print(f"  {key:<20} ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[key] = {"error": str(e)}

    # Save results
    out_path = Path("archive/logs/_diag_round42_sic_static.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")
    print()
    print("Note: static track gives LOWER improvement than agent track.")
    print("Paper targets require CMA-PPO dynamic N^GB_i configuration.")
    print("This diagnostic only verifies SIC behavior direction, not magnitude.")


if __name__ == "__main__":
    main()
