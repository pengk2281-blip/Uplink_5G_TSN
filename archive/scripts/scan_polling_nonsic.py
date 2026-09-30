"""Round 31: Polling scan under NON-SIC GB model.

Goal: Test whether increasing gb_polling_ctus_per_reserved_slot beyond 1.0
improves BeH (currently 69.89% vs paper ~100%) without breaking other
scenarios. Paper L639 says "BS allocates the reserved CTU via polling to
each flow" — this can be read as "each reserved CTU serves one flow"
(N^GB_i = reserved CTU count, not reserved slot count). With CTU density
~8 CTU/slot, polling=2-4 is a plausible paper-faithful reinterpretation.

Constraints:
- Keep NON-SIC GB decoding (Round 20 fix, matches Fig.8 +24.02%)
- Keep per-flow RTT (Round 7 fix, Round 30 revert confirmed best)
- Keep agent track with paper_dynamic_repetition (R27 best NormL1=0.2785)
- Keep single polling attempt (T_retrans=1, Algorithm 1 Line 7)

Output: scan_polling_nonsic_results.json with per-scenario metrics and
NormL1 for each polling value.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

# Monkey-patch make_sim_from_profile to override polling parameter
import reproduction.fig67 as fig67_mod

ORIGINAL_MAKE_SIM = fig67_mod.make_sim_from_profile


def patched_make_sim_with_polling(polling_value: float):
    """Return a make_sim_from_profile variant that overrides polling."""
    def _patched(num_devices, num_subframes, distribution, scenario, t_sub,
                 fig67_assumption_profile):
        sim = ORIGINAL_MAKE_SIM(
            num_devices, num_subframes, distribution, scenario, t_sub,
            fig67_assumption_profile,
        )
        sim.params.gb_polling_ctus_per_reserved_slot = polling_value
        return sim
    return _patched


def run_one_polling(polling_value: float, num_subframes: int = 1000,
                     eval_runs: int = 1, seed: int = 42) -> dict:
    """Run all 4 scenarios with a given polling value."""
    # Apply monkey-patch
    fig67_mod.make_sim_from_profile = patched_make_sim_with_polling(polling_value)

    try:
        from reproduction.assumptions import PAPER_TARGETS
        scenarios = [
            ("beta", "light", "BeL"),
            ("poisson", "light", "PoL"),
            ("beta", "heavy", "BeH"),
            ("poisson", "heavy", "PoH"),
        ]
        results = {"polling": polling_value, "scenarios": {}}
        norm_l1_sum = 0.0
        norm_l1_count = 0

        for idx, (dist, scen, label) in enumerate(scenarios):
            print(f"\n[{label}] polling={polling_value} ...", flush=True)
            try:
                metrics = fig67_mod.run_case(
                    distribution=dist,
                    scenario=scen,
                    num_subframes=num_subframes,
                    eval_runs=eval_runs,
                    seed=seed + idx,
                    fig67_assumption_profile="paper_public",
                    quiet=True,
                    track="agent",
                    success_metric="deadline_satisfied",
                )
            except Exception as e:
                print(f"  ERROR: {e}", flush=True)
                results["scenarios"][label] = {"error": str(e)}
                continue

            # Find the paper target metric (overall or peak)
            spec = PAPER_TARGETS[(dist, scen)]
            metric_name = str(spec["metric"])
            target = float(spec["target"])
            value = float(metrics[metric_name])
            abs_err = abs(value - target)
            norm_err = abs_err / abs(target) if target else abs_err

            # BeH is qualitative ("more than about one time"), excluded from NormL1
            is_qualitative = bool(spec.get("qualitative", False))

            entry = {
                "metric": metric_name,
                "value": value,
                "target": target,
                "abs_error": abs_err,
                "normalized_abs_error": norm_err,
                "qualitative": is_qualitative,
                "overall": float(metrics.get("overall", 0.0)),
                "peak": float(metrics.get("peak", 0.0)),
            }
            if "paper_wording" in spec:
                entry["paper_wording"] = str(spec["paper_wording"])
            results["scenarios"][label] = entry

            if not is_qualitative:
                norm_l1_sum += norm_err
                norm_l1_count += 1

            print(f"  {label}: {value:.2f}% (target {target:.2f}%, "
                  f"abs_err {abs_err:.2f}pp, norm_err {norm_err:.4f})",
                  flush=True)

        results["norm_l1"] = norm_l1_sum / norm_l1_count if norm_l1_count else 0.0
        results["norm_l1_count"] = norm_l1_count
        print(f"\n>> polling={polling_value}: NormL1={results['norm_l1']:.4f} "
              f"(R27 baseline=0.2785)", flush=True)
        return results
    finally:
        # Restore original
        fig67_mod.make_sim_from_profile = ORIGINAL_MAKE_SIM


def main():
    polling_values = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    all_results = []
    baseline_norm_l1 = 0.2785  # R27

    for pv in polling_values:
        print(f"\n{'='*70}")
        print(f"Polling scan: polling={pv}")
        print(f"{'='*70}", flush=True)
        res = run_one_polling(pv)
        all_results.append(res)

    # Summary
    print(f"\n{'='*70}")
    print("POLLING SCAN SUMMARY (NON-SIC GB, agent track, 1000sf)")
    print(f"{'='*70}")
    print(f"{'polling':>8} {'BeL':>8} {'PoL':>8} {'BeH':>8} {'PoH':>8} "
          f"{'NormL1':>8} {'vs_R27':>8}")
    print("-" * 70)
    for r in all_results:
        sc = r.get("scenarios", {})
        bel = sc.get("BeL", {}).get("value", -1)
        pol = sc.get("PoL", {}).get("value", -1)
        beh = sc.get("BeH", {}).get("value", -1)
        poh = sc.get("PoH", {}).get("value", -1)
        nl1 = r.get("norm_l1", -1)
        delta = nl1 - baseline_norm_l1 if nl1 >= 0 else 0
        marker = " (R27)" if abs(r.get("polling", -1) - 1.0) < 1e-9 else ""
        print(f"{r.get('polling', -1):>8.1f} {bel:>8.2f} {pol:>8.2f} "
              f"{beh:>8.2f} {poh:>8.2f} {nl1:>8.4f} {delta:>+8.4f}{marker}")

    # Save results
    out_path = Path("scan_polling_nonsic_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "baseline_r27_norm_l1": baseline_norm_l1,
            "config": {
                "gb_model": "NON-SIC (Round 20)",
                "rtt_model": "per-flow Eq.(6) (Round 7)",
                "track": "agent (paper_dynamic_repetition)",
                "num_subframes": 1000,
                "eval_runs": 1,
                "success_metric": "deadline_satisfied",
            },
            "paper_targets": {
                "BeL": 13.71, "PoL": 8.68, "BeH": 100.0, "PoH": 40.13,
            },
            'results': all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
