"""Round 45 diagnostic: FSPL d^-2 + N0=-132 dBm as TOTAL noise.

ROOT CAUSE ANALYSIS (Round 44 finding):
- Round 44 tested d^-2 + PSD noise (-73.43 dBm) → BeH failed (67.56%)
- This was the WRONG combination: PSD noise is non-physical (42 dB above
  thermal noise) and makes SINR too low for far devices.
- The CORRECT paper-faithful combination is d^-2 + TOTAL noise (-132 dBm):
  * Paper L845-846: "free space path-loss (FSPL) model" → d^-2
  * Table III: N0 = -132 dBm (treat as total per-RB noise, despite
    "PSD" wording in L926-927 which is ambiguous)
  * This gives SINR at 1km = -80 - (-132) = 52 dB (well above -3 dB threshold)
  * All devices pass SINR → GF success is collision-limited (paper's focus)

EXPECTED OUTCOMES:
- PoH: GF success increases (26% → ~60%), MCG baseline increases,
  improvement ratio decreases (46.89% → ~40%)
- BeH: GF success at peak increases, but collision rate at peak is high,
  so improvement remains >100% (qualitative target)
- SIC effectiveness decreases (power disparity 25:1 vs 625:1), but
  singleton CTUs dominate so net GF success still improves
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from reproduction.fig67 import make_sim_from_profile, scenario_devices, paper_t_sub


def run_scenario(dist: str, scen: str, num_subframes: int = 200):
    """Run one scenario and return key metrics."""
    np.random.seed(42)
    sim = make_sim_from_profile(
        scenario_devices(scen),
        num_subframes=num_subframes,
        distribution=dist,
        scenario=scen,
        t_sub=paper_t_sub(dist, scen),
    )

    print(f"\n{'='*80}")
    print(f"Scenario: {dist}/{scen} ({sim.num_devices} devices, {num_subframes} sf)")
    print(f"  path_loss_exponent: {sim.params.path_loss_exponent}")
    print(f"  noise_power_dbm: {sim.params.noise_power_dbm}")
    print(f"  noise_power_mw: {sim.params.noise_power_mw:.4e}")
    print(f"  gb_polling: {sim.params.gb_polling_ctus_per_reserved_slot}")
    print(f"  sinr_threshold: {sim.params.sinr_threshold_db} dB")
    print(f"{'='*80}")

    results = sim.run_5g_side_comparison(num_runs=1, success_metric="deadline_satisfied")

    # Extract key metrics
    gb_total = results.get("gb_enhanced_total", 0)
    mcg_total = results.get("mcg_no_gb_total", 0)
    scg_total = results.get("scg_total", 0)

    overall_imp = (gb_total - mcg_total) / max(1, mcg_total) * 100
    peak_imp = 0.0
    if "run_peak_improvements" in results:
        peak_imp = float(np.mean(results["run_peak_improvements"]))

    # Diagnostics
    diag = results.get("diagnostics", {})
    def _get_total(key):
        v = diag.get(key, 0)
        if isinstance(v, (list, np.ndarray)):
            return sum(v)
        return int(v) if v else 0
    gf_success = _get_total("gf_success")
    gf_failed = _get_total("gf_failed")
    gf_collision = _get_total("gf_collision_failed")
    gf_sinr = _get_total("gf_sinr_failed")
    gb_attempted = _get_total("gb_attempted")
    gb_success = _get_total("gb_success")
    singleton_ctus = _get_total("singleton_ctus")
    collision_ctus = _get_total("collision_ctus")
    idle_ctus = _get_total("idle_ctus")

    total_gf = gf_success + gf_failed
    total_ctus = singleton_ctus + collision_ctus + idle_ctus

    print(f"\nResults:")
    print(f"  GB-enhanced total: {gb_total:.0f}")
    print(f"  MCG total:         {mcg_total:.0f}")
    print(f"  SCG total:         {scg_total:.0f}")
    print(f"  Overall improvement: {overall_imp:.2f}%")
    print(f"  Peak improvement:    {peak_imp:.2f}%")
    print(f"\nDiagnostics:")
    print(f"  GF success rate: {gf_success}/{total_gf} = {gf_success/max(1,total_gf)*100:.1f}%")
    print(f"  GF failure: collision={gf_collision} ({gf_collision/max(1,gf_failed)*100:.1f}%), "
          f"SINR={gf_sinr} ({gf_sinr/max(1,gf_failed)*100:.1f}%)")
    print(f"  GB success rate: {gb_success}/{gb_attempted} = {gb_success/max(1,gb_attempted)*100:.1f}%")
    print(f"  CTU dist: singleton={singleton_ctus} ({singleton_ctus/max(1,total_ctus)*100:.1f}%), "
          f"collision={collision_ctus} ({collision_ctus/max(1,total_ctus)*100:.1f}%), "
          f"idle={idle_ctus} ({idle_ctus/max(1,total_ctus)*100:.1f}%)")

    return {
        "dist": dist,
        "scen": scen,
        "overall": overall_imp,
        "peak": peak_imp,
        "gb_total": gb_total,
        "mcg_total": mcg_total,
        "gf_success_rate": gf_success / max(1, total_gf) * 100,
        "gf_collision_fail": gf_collision,
        "gf_sinr_fail": gf_sinr,
        "gb_success_rate": gb_success / max(1, gb_attempted) * 100,
        "singleton_rate": singleton_ctus / max(1, total_ctus) * 100,
        "collision_rate": collision_ctus / max(1, total_ctus) * 100,
    }


def main():
    print("=" * 80)
    print("Round 45 Diagnostic: FSPL d^-2 + TOTAL noise (-132 dBm)")
    print("=" * 80)
    print()
    print("Paper-faithful interpretation:")
    print("  Path loss: FSPL d^-2 (paper L845-846 explicit)")
    print("  Noise: N0=-132 dBm as TOTAL per-RB noise (Table III)")
    print("  Result: All devices have SINR >> threshold")
    print("  GF success is collision-limited (paper's focus)")
    print()

    # Paper targets
    targets = {
        ("beta", "light"): ("peak", 13.71),
        ("beta", "heavy"): ("peak", 100.0),
        ("poisson", "light"): ("overall", 8.68),
        ("poisson", "heavy"): ("overall", 40.13),
    }

    all_results = {}
    for (dist, scen), (metric, target) in targets.items():
        r = run_scenario(dist, scen, num_subframes=200)
        actual = r[metric]
        delta = actual - target
        sign = "+" if delta >= 0 else ""
        status = "PASS" if abs(delta) <= 5.0 else ("WARN" if abs(delta) <= 15.0 else "FAIL")
        print(f"\n  {dist}/{scen}: {metric}={actual:.2f}% (target {target:.2f}%, "
              f"delta {sign}{delta:.2f}pp) [{status}]")
        all_results[f"{dist}_{scen}"] = {**r, "target": target, "metric": metric,
                                          "delta": delta, "status": status}

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY: Round 45 (FSPL d^-2 + total noise)")
    print("=" * 80)
    print(f"  {'Scenario':<20} {'Metric':<10} {'Actual':>8} {'Target':>8} {'Delta':>8} {'Status':>6}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    for key, r in all_results.items():
        if "delta" in r:
            sign = "+" if r["delta"] >= 0 else ""
            print(f"  {key:<20} {r['metric']:<10} {r[r['metric']]:>7.2f}% {r['target']:>7.2f}% "
                  f"{sign}{r['delta']:>7.2f}  [{r['status']}]")

    # NormL1
    valid = {k: v for k, v in all_results.items() if "delta" in v}
    if valid:
        total_abs_err = sum(abs(r["delta"]) for r in valid.values())
        total_norm_err = sum(abs(r["delta"]) / abs(r["target"]) for r in valid.values() if r["target"] != 0)
        print(f"\n  Absolute L1 error:  {total_abs_err:.2f} pp")
        print(f"  Normalized L1:      {total_norm_err:.4f}")

    # Save
    out_path = Path("archive/logs/_diag_round45_fspl_total.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
