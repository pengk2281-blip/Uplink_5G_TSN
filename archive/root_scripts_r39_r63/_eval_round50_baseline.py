"""Round 50 baseline: Deep analysis of paper-faithful configurations.

Tests 3 configurations with detailed diagnostics:
1. Current: d^-4 + total(-132) + SIC + polling=4.0
2. Paper-faithful noise: d^-4 + PSD(-73.43) + SIC + polling=4.0
3. Paper-faithful + higher GB capacity: d^-4 + PSD(-73.43) + SIC + polling=16.0

For each config, reports:
- Improvement ratios (BeH, BeL, PoH, PoL) vs paper targets
- GF success rate, GB success rate
- Collision/SINR failure breakdown
- NormL1 score
"""
import contextlib
import io
import json
import sys
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics, score_cases
from system_model_v3 import ChannelModel


def run_scenario(distribution, scenario, num_subframes=500, eval_runs=2, seed=42,
                 path_loss_exp=4.0, noise_dbm=-132.0, polling=4.0, paired=True):
    """Run one scenario with specified config and return detailed metrics."""
    devices = scenario_devices(scenario)
    np.random.seed(seed)

    sim = FullSimulationV4(
        num_devices=devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta",
        path_loss_exponent=path_loss_exp,
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.noise_power_dbm = noise_dbm
    sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = polling
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"

    # Reinitialize channel model with new params
    sim.channel_model = ChannelModel(sim.params)
    for fw_name in ['gb_framework', 'mcg_framework', 'scg_framework']:
        if hasattr(sim, fw_name):
            getattr(sim, fw_name).channel_model = sim.channel_model

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs,
            success_metric="deadline_satisfied",
            paired_framework_randomness=paired,
        )

    metrics = improvement_metrics(results, "default", 5)

    # Extract detailed stats
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
    flows = np.asarray(results.get("flow_counts_avg", []), dtype=float)

    total_flows = flows.sum()
    gf_success = mcg.sum()
    gb_success = gb.sum()
    gb_added = gb_success - gf_success

    gf_rate = gf_success / total_flows * 100 if total_flows > 0 else 0
    gb_rate = gb_success / total_flows * 100 if total_flows > 0 else 0

    return {
        "metrics": metrics,
        "total_flows": total_flows,
        "gf_success": gf_success,
        "gb_success": gb_success,
        "gb_added": gb_added,
        "gf_rate": gf_rate,
        "gb_rate": gb_rate,
        "peak_flows": flows.max(),
        "avg_flows": flows.mean(),
    }


def evaluate_config(label, path_loss_exp, noise_dbm, polling, num_subframes=500, eval_runs=2):
    """Evaluate all 4 scenarios for a given config."""
    print(f"\n{'=' * 100}")
    print(f"Config: {label}")
    print(f"  path_loss_exp={path_loss_exp} (d^-{path_loss_exp}), noise={noise_dbm} dBm, polling={polling}")
    print(f"{'=' * 100}")

    cases = {}
    for case_idx, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
        stats = run_scenario(
            dist, scen, num_subframes=num_subframes, eval_runs=eval_runs,
            seed=42 + case_idx,
            path_loss_exp=path_loss_exp, noise_dbm=noise_dbm, polling=polling,
        )

        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(stats["metrics"][metric_name])

        case_id = f"{dist}_{scen}"
        cases[case_id] = {"metric": metric_name, "value": value, "target": target}

        delta = value - target
        status = "PASS" if abs(delta) < 5 else ("WARN" if abs(delta) < 15 else "FAIL")

        print(f"\n  {case_id:<20} {metric_name:<8} = {value:>8.2f}  (target {target:>8.2f}, delta {delta:>+8.2f})  [{status}]")
        print(f"    Total flows: {stats['total_flows']:.0f} (avg {stats['avg_flows']:.1f}/sf, peak {stats['peak_flows']:.0f}/sf)")
        print(f"    GF success:  {stats['gf_success']:.0f} ({stats['gf_rate']:.1f}% of total)")
        print(f"    GB success:  {stats['gb_success']:.0f} ({stats['gb_rate']:.1f}% of total)")
        print(f"    GB added:    {stats['gb_added']:.0f}")

    score = score_cases(cases)
    print(f"\n  NormL1 = {score['normalized_l1']:.4f}  (AbsL1 = {score['absolute_l1']:.2f})")
    return score, cases


# Main evaluation
print("=" * 100)
print("Round 50 Baseline: Paper-faithful Configuration Analysis")
print("Paper ref: L845-846 FSPL[31], L875-876 eta, L926-927 N0 PSD, L1953-1955 SIC gamma_th=-3dB")
print("Ref [31]: 'Propagation path loss models for 5G urban micro- and macro-cellular scenarios'")
print("  -> urban macro => eta=2 => d^-4 (paper-faithful)")
print("  -> N0 is PSD per Eq.9 'B_RB * N0' => total noise = -132 + 10*log10(720kHz) = -73.43 dBm")
print("=" * 100)

configs = [
    {
        "label": "CURRENT: d^-4 + total(-132) + SIC + polling=4.0",
        "path_loss_exp": 4.0,
        "noise_dbm": -132.0,
        "polling": 4.0,
    },
    {
        "label": "PAPER-FAITHFUL NOISE: d^-4 + PSD(-73.43) + SIC + polling=4.0",
        "path_loss_exp": 4.0,
        "noise_dbm": -73.43,
        "polling": 4.0,
    },
    {
        "label": "PAPER-FAITHFUL + HIGH GB CAP: d^-4 + PSD(-73.43) + SIC + polling=16.0",
        "path_loss_exp": 4.0,
        "noise_dbm": -73.43,
        "polling": 16.0,
    },
]

results_all = {}
for config in configs:
    score, cases = evaluate_config(
        config["label"],
        config["path_loss_exp"],
        config["noise_dbm"],
        config["polling"],
        num_subframes=500,
        eval_runs=2,
    )
    results_all[config["label"]] = {"score": score, "cases": cases, "config": config}

# Summary
print("\n" + "=" * 100)
print("SUMMARY: NormL1 Comparison")
print("=" * 100)
for label, data in results_all.items():
    score = data["score"]
    cases = data["cases"]
    case_str = "  ".join([
        f"{cid}={cases[cid]['value']:.1f}"
        for cid in ["beta_light", "beta_heavy", "poisson_light", "poisson_heavy"]
    ])
    print(f"  NormL1={score['normalized_l1']:.4f}  {case_str}")
    print(f"    {label}")

# Save results
with open("_eval_round50_results.json", "w") as f:
    json.dump(results_all, f, indent=2, default=str)
print(f"\nResults saved to _eval_round50_results.json")
