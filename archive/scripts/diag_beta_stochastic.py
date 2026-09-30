"""Diagnose whether Beta traffic should be stochastic (Binomial sampling).

Question: Code uses deterministic num_active = int(M * rho) for Beta.
Paper Eq.(28) defines rho(tau) as "flow instantaneous rate" (not PMF).
3GPP TR 38.824 typically models Beta arrival as Binomial(M, rho(tau))
per subframe. Does stochastic Beta improve reproduction?

Approach:
- Patch FlowGenerator._generate_beta_flows to use Binomial sampling
- Run 4 scenarios (BeL, PoL, BeH, PoH) with both deterministic and stochastic
- Compare NormL1 and per-scenario metrics

Note: Poisson is already stochastic (np.random.poisson). Only Beta changes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import reproduction.fig67 as fig67_mod
from reproduction.core.simulation_v4 import FlowGenerator


ORIGINAL_BETA = FlowGenerator._generate_beta_flows


def stochastic_beta(self, current_subframe, total_subframes):
    """Beta with Binomial sampling: num_active ~ Binomial(M, rho(tau))."""
    flows = []
    alpha, beta_param = 3.0, 4.0
    tau_norm = current_subframe / max(total_subframes - 1, 1)

    import scipy.special
    beta_norm = scipy.special.beta(alpha, beta_param)
    rho = (tau_norm ** (alpha - 1) * (1 - tau_norm) ** (beta_param - 1)) / (beta_norm * self.t_sub)

    # Stochastic: each device independently active with probability rho
    # => num_active ~ Binomial(M, rho)
    # Cap rho at 1.0 to avoid invalid probability (shouldn't happen with proper norm)
    p = min(1.0, max(0.0, rho))
    num_active = np.random.binomial(self.num_devices, p)

    if num_active > 0:
        active_indices = np.random.choice(self.num_devices, size=num_active, replace=False)
        for idx in active_indices:
            device = self.devices[idx]
            flow = self._create_flow(idx, current_subframe)
            flows.append((device, flow))

    return flows


def run_one_config(label: str, num_subframes: int = 1000, seed: int = 42) -> dict:
    """Run all 4 scenarios with current Beta implementation."""
    from reproduction.assumptions import PAPER_TARGETS

    scenarios = [
        ("beta", "light", "BeL"),
        ("poisson", "light", "PoL"),
        ("beta", "heavy", "BeH"),
        ("poisson", "heavy", "PoH"),
    ]
    results = {"label": label, "scenarios": {}}
    norm_l1_sum = 0.0
    norm_l1_count = 0

    for idx, (dist, scen, lbl) in enumerate(scenarios):
        print(f"\n[{lbl}] {label} ...", flush=True)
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
            results["scenarios"][lbl] = {"error": str(e)}
            continue

        spec = PAPER_TARGETS[(dist, scen)]
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        abs_err = abs(value - target)
        norm_err = abs_err / abs(target) if target else abs_err
        is_qualitative = bool(spec.get("qualitative", False))

        results["scenarios"][lbl] = {
            "value": value, "target": target,
            "abs_error": abs_err, "normalized_abs_error": norm_err,
            "qualitative": is_qualitative,
        }
        if not is_qualitative:
            norm_l1_sum += norm_err
            norm_l1_count += 1
        print(f"  {lbl}: {value:.2f}% (target {target:.2f}%, norm_err {norm_err:.4f})", flush=True)

    results["norm_l1"] = norm_l1_sum / norm_l1_count if norm_l1_count else 0.0
    print(f"\n>> {label}: NormL1={results['norm_l1']:.4f}", flush=True)
    return results


def main():
    configs = [
        ("deterministic_beta", ORIGINAL_BETA),
        ("stochastic_beta_binomial", stochastic_beta),
    ]
    all_results = []

    for label, beta_impl in configs:
        print(f"\n{'='*70}")
        print(f"Config: {label}")
        print(f"{'='*70}", flush=True)
        FlowGenerator._generate_beta_flows = beta_impl
        try:
            r = run_one_config(label)
            all_results.append(r)
        finally:
            FlowGenerator._generate_beta_flows = ORIGINAL_BETA

    # Summary
    print(f"\n{'='*70}")
    print("BETA STOCHASTIC vs DETERMINISTIC SUMMARY (1000sf, agent track)")
    print(f"{'='*70}")
    print(f"{'config':>28} {'BeL':>8} {'PoL':>8} {'BeH':>8} {'PoH':>8} {'NormL1':>8}")
    print("-" * 70)
    for r in all_results:
        sc = r.get("scenarios", {})
        bel = sc.get("BeL", {}).get("value", -1)
        pol = sc.get("PoL", {}).get("value", -1)
        beh = sc.get("BeH", {}).get("value", -1)
        poh = sc.get("PoH", {}).get("value", -1)
        nl1 = r.get("norm_l1", -1)
        print(f"{r.get('label', '?'):>28} {bel:>8.2f} {pol:>8.2f} "
              f"{beh:>8.2f} {poh:>8.2f} {nl1:>8.4f}")

    out = Path("diag_beta_stochastic_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "paper_targets": {"BeL": 13.71, "PoL": 8.68, "BeH": 100.0, "PoH": 40.13},
            'results': all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out}", flush=True)


if __name__ == "__main__":
    main()
