"""Round 46: Comprehensive agent-track evaluation with root-cause diagnostics.

PURPOSE: Deep analysis of why BeH/PoH overshoot paper targets, identifying
paper-faithful fixes. Compares agent vs static track, extracts GF/GB success
rates, and analyzes the agent's N^GB_i configuration choices.

Paper targets:
  - BeL (peak):       13.71%
  - BeH (peak):       ~100% (qualitative "more than about one time")
  - PoL (overall):    8.68%
  - PoH (overall):    40.13%

Paper-faithful config (Round 45):
  - Path loss: d^-4 (eta=2, urban macro per ref [31])
  - Noise: -132 dBm total per-RB noise (Table III value)
  - GB: SIC decoding (Algorithm 2), capacity=24 (polling=4.0)
  - Track: agent (CMA-PPO, 3D action {N_CTU, N_r, N_GB})
"""
from __future__ import annotations

import sys
import json
import contextlib
import io
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.fig67 import run_case, make_sim_from_profile, scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS


class NullDev:
    def write(self, s): pass
    def flush(self): pass


def run_agent_eval(dist, scen, num_subframes=1000, eval_runs=3, seed=42):
    """Run agent-track evaluation and return metrics."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = run_case(
                distribution=dist,
                scenario=scen,
                num_subframes=num_subframes,
                eval_runs=eval_runs,
                seed=seed,
                track="agent",
                quiet=True,
                success_metric="deadline_satisfied",
            )
        return metrics
    except Exception as e:
        return {"error": str(e)}


def run_static_diag(dist, scen, num_subframes=200):
    """Run static-track diagnostic with detailed GF/GB metrics."""
    np.random.seed(42)
    sim = make_sim_from_profile(
        scenario_devices(scen),
        num_subframes=num_subframes,
        distribution=dist,
        scenario=scen,
        t_sub=paper_t_sub(dist, scen),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(num_runs=1, success_metric="deadline_satisfied")

    gb_total = results.get("gb_enhanced_total", 0)
    mcg_total = results.get("mcg_no_gb_total", 0)
    scg_total = results.get("scg_total", 0)
    overall_imp = (gb_total - mcg_total) / max(1, mcg_total) * 100
    peak_imp = float(np.mean(results.get("run_peak_improvements", [0]))) if "run_peak_improvements" in results else 0.0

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

    return {
        "gb_total": gb_total, "mcg_total": mcg_total, "scg_total": scg_total,
        "overall_imp": overall_imp, "peak_imp": peak_imp,
        "gf_success": gf_success, "gf_failed": gf_failed,
        "gf_success_rate": gf_success / max(1, total_gf) * 100,
        "gf_collision_fail": gf_collision,
        "gf_sinr_fail": gf_sinr,
        "gf_collision_pct": gf_collision / max(1, gf_failed) * 100,
        "gf_sinr_pct": gf_sinr / max(1, gf_failed) * 100,
        "gb_attempted": gb_attempted,
        "gb_success": gb_success,
        "gb_success_rate": gb_success / max(1, gb_attempted) * 100,
        "singleton_rate": singleton_ctus / max(1, total_ctus) * 100,
        "collision_rate": collision_ctus / max(1, total_ctus) * 100,
        "idle_rate": idle_ctus / max(1, total_ctus) * 100,
        "avg_active_per_sf": total_gf / num_subframes,
    }


def main():
    print("=" * 90)
    print("Round 46: Comprehensive Agent-Track Evaluation + Root Cause Analysis")
    print("=" * 90)
    print()
    print("Paper-faithful config: d^-4 + total noise(-132dBm) + SIC + polling=4.0 + agent track")
    print()

    scenarios = [
        ("beta", "light", "peak", 13.71),
        ("beta", "heavy", "peak", 100.0),
        ("poisson", "light", "overall", 8.68),
        ("poisson", "heavy", "overall", 40.13),
    ]

    # ── Part 1: Agent-track evaluation ──
    print("─" * 90)
    print("PART 1: Agent-track evaluation (1000sf, 3 runs)")
    print("─" * 90)
    print(f"  {'Scenario':<20} {'Metric':<10} {'Actual':>8} {'Target':>8} {'Delta':>8} {'Status':>6}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")

    agent_results = {}
    for dist, scen, metric, target in scenarios:
        key = f"{dist}_{scen}"
        metrics = run_agent_eval(dist, scen)
        if "error" in metrics:
            print(f"  {key:<20} ERROR: {metrics['error']}")
            agent_results[key] = {"error": metrics["error"]}
            continue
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
        agent_results[key] = {
            "metric": metric, "value": value, "target": target,
            "delta": delta, "status": status,
            "overall": metrics.get("overall", 0.0),
            "peak": metrics.get("peak", 0.0),
        }

    valid = {k: v for k, v in agent_results.items() if "delta" in v}
    if valid:
        norm_l1 = sum(abs(r["delta"]) / abs(r["target"]) for r in valid.values() if r["target"] != 0)
        print(f"\n  Agent NormL1: {norm_l1:.4f}")

    # ── Part 2: Static-track diagnostic ──
    print("\n" + "─" * 90)
    print("PART 2: Static-track diagnostic (200sf, detailed GF/GB metrics)")
    print("─" * 90)

    static_results = {}
    for dist, scen, metric, target in scenarios:
        key = f"{dist}_{scen}"
        d = run_static_diag(dist, scen)
        static_results[key] = d
        actual = d["peak_imp"] if metric == "peak" else d["overall_imp"]
        delta = actual - target
        sign = "+" if delta >= 0 else ""
        print(f"\n  {key} (metric={metric}, target={target}%):")
        print(f"    Static actual:   {actual:.2f}% (delta {sign}{delta:.2f}pp)")
        print(f"    GF success:      {d['gf_success']}/{d['gf_success']+d['gf_failed']} = {d['gf_success_rate']:.1f}%")
        print(f"    GF fail reason:  collision={d['gf_collision_fail']} ({d['gf_collision_pct']:.1f}%), SINR={d['gf_sinr_fail']} ({d['gf_sinr_pct']:.1f}%)")
        print(f"    GB success:      {d['gb_success']}/{d['gb_attempted']} = {d['gb_success_rate']:.1f}%")
        print(f"    CTU dist:        singleton={d['singleton_rate']:.1f}%, collision={d['collision_rate']:.1f}%, idle={d['idle_rate']:.1f}%")
        print(f"    Avg active/sf:   {d['avg_active_per_sf']:.1f}")
        print(f"    GB/MCG totals:   GB={d['gb_total']}, MCG={d['mcg_total']}, SCG={d['scg_total']}")

    # ── Part 3: Root cause analysis ──
    print("\n" + "─" * 90)
    print("PART 3: Root Cause Analysis")
    print("─" * 90)

    for key in ["beta_heavy", "poisson_heavy"]:
        d = static_results[key]
        print(f"\n  {key}:")
        print(f"    Improvement = GB_success / GF_success = {d['gb_success']} / {d['gf_success']} = {d['gb_success']/max(1,d['gf_success'])*100:.1f}%")
        print(f"    GF fail: collision={d['gf_collision_fail']} ({d['gf_collision_pct']:.0f}%), SINR={d['gf_sinr_fail']} ({d['gf_sinr_pct']:.0f}%)")
        if d['gf_sinr_fail'] > d['gf_collision_fail']:
            print(f"    → SINR-dominated (GB can't help SINR failures)")
        else:
            print(f"    → Collision-dominated (GB can help)")

    # ── Part 4: Comparison summary ──
    print("\n" + "─" * 90)
    print("PART 4: Agent vs Static comparison")
    print("─" * 90)
    print(f"  {'Scenario':<20} {'Agent':>8} {'Static':>8} {'Target':>8} {'AgentΔ':>8} {'StaticΔ':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for dist, scen, metric, target in scenarios:
        key = f"{dist}_{scen}"
        agent_val = agent_results.get(key, {}).get(metric, 0.0) if "error" not in agent_results.get(key, {}) else 0.0
        static_val = static_results[key]["peak_imp"] if metric == "peak" else static_results[key]["overall_imp"]
        a_delta = agent_val - target
        s_delta = static_val - target
        sign_a = "+" if a_delta >= 0 else ""
        sign_s = "+" if s_delta >= 0 else ""
        print(f"  {key:<20} {agent_val:>7.2f}% {static_val:>7.2f}% {target:>7.2f}% {sign_a}{a_delta:>7.2f} {sign_s}{s_delta:>7.2f}")

    # Save
    out = Path("archive/logs/_eval_round46_agent.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump({"agent": agent_results, "static": static_results}, f, indent=2, default=str)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
