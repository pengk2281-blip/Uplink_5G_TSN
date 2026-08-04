"""Round 44 evaluation: static-track Fig.6/7 with FSPL d^-2 + N0 as PSD.

Round 44 fixes (2026-07-29):
1. Path loss: d^-4 → d^-2 (FSPL) per paper L845-846 "free space path-loss model"
2. Noise: N0=-132 dBm treated as PSD (dBm/Hz) per paper L926-927, total noise
   = N0 + 10*log10(B_RB) = -132 + 58.57 = -73.43 dBm

This gives realistic SINR near the -3 dB threshold at average distance (~667m),
matching the paper's collision/SIC success profile.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.fig67 import run_case


def main():
    print("=" * 80)
    print("Round 44 Static Evaluation: FSPL d^-2 + N0 as PSD")
    print("=" * 80)
    print()
    print("Round 44 fixes:")
    print("  Path loss: d^-4 → d^-2 (FSPL) per paper L845-846")
    print("  Noise: N0=-132 dBm as PSD (dBm/Hz), total = -73.43 dBm per Eq.9")
    print("  Expected SINR at 667m: ~-3.4 dB (near threshold)")
    print()

    scenarios = [
        ("beta", "light", "peak", 13.71),
        ("beta", "heavy", "peak", 100.0),
        ("poisson", "light", "overall", 8.68),
        ("poisson", "heavy", "overall", 40.13),
    ]

    print("-" * 80)
    print("Running static-track cases (1000sf, 3 runs each)...")
    print("-" * 80)
    print(f"  {'Scenario':<20} {'Metric':<10} {'Actual':>8} {'Target':>8} {'Delta':>8} {'Status':>6}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")

    results = {}
    for dist, scen, metric, target in scenarios:
        key = f"{dist}_{scen}"
        try:
            metrics = run_case(
                distribution=dist,
                scenario=scen,
                num_subframes=1000,
                eval_runs=3,
                seed=42,
                track="static",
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

    # Compute NormL1
    valid = {k: v for k, v in results.items() if "delta" in v}
    if valid:
        total_abs_err = sum(abs(r["delta"]) for r in valid.values())
        total_norm_err = sum(abs(r["delta"]) / abs(r["target"]) for r in valid.values() if r["target"] != 0)
        print()
        print(f"  Absolute L1 error:  {total_abs_err:.2f} pp")
        print(f"  Normalized L1:      {total_norm_err:.4f}")

    # Save results
    out_path = Path("archive/logs/_eval_round44_static.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
