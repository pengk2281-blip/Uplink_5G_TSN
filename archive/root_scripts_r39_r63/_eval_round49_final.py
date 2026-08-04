"""Round 49 final evaluation: Comprehensive test of current SIC + d^-4 config.

Tests:
1. Current config (d^-4, total(-132), SIC, polling=4.0) with 1000sf × 3 runs
2. Same config with paired_framework_randomness=True
3. Same config with peak_window_mode='paper_peak'
"""
import contextlib
import io
import json
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics, score_cases


def make_sim():
    sim = FullSimulationV4(
        num_devices=10000,  # will be overridden
        num_subframes=1000,
        distribution="beta",
        scenario="light",
        t_sub=1000,
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta",
        path_loss_exponent=4.0,
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.noise_power_dbm = -132.0
    sim.params.noise_power_mw = 10 ** (-132.0 / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"
    return sim


def run_scenario(distribution, scenario, num_subframes=1000, eval_runs=3, seed=42,
                 paired=False, peak_mode="default"):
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
        path_loss_exponent=4.0,
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.noise_power_dbm = -132.0
    sim.params.noise_power_mw = 10 ** (-132.0 / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=eval_runs,
            success_metric="deadline_satisfied",
            paired_framework_randomness=paired,
        )

    metrics = improvement_metrics(results, peak_mode, 5)
    return metrics, results


# Test configurations
test_configs = [
    {"label": "unpaired, default peak", "paired": False, "peak_mode": "default"},
    {"label": "paired, default peak",   "paired": True,  "peak_mode": "default"},
    {"label": "unpaired, paper_peak",   "paired": False, "peak_mode": "paper_peak"},
    {"label": "paired, paper_peak",     "paired": True,  "peak_mode": "paper_peak"},
]

print("=" * 130)
print("Round 49 Final Evaluation: d^-4 + total(-132) + SIC + polling=4.0")
print("Paper: L845-846 FSPL[31], L875-876 eta, L926-927 N0 PSD, L1953-1954 SIC, L1955 gamma_th=-3dB")
print("=" * 130)

for config in test_configs:
    print(f"\nConfig: {config['label']}")
    print("-" * 130)

    cases = {}
    for case_idx, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
        metrics, results = run_scenario(
            dist, scen, num_subframes=1000, eval_runs=3, seed=42 + case_idx,
            paired=config["paired"], peak_mode=config["peak_mode"]
        )
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])

        case_id = f"{dist}_{scen}"
        cases[case_id] = {"metric": metric_name, "value": value, "target": target}

        # Also get peak window info
        lo = metrics.get("peak_window_lo", "?")
        hi = metrics.get("peak_window_hi", "?")

        delta = value - target
        status = "PASS" if abs(delta) < 5 else ("WARN" if abs(delta) < 15 else "FAIL")
        print(f"  {case_id:<20} {metric_name:<8} = {value:>8.2f}  (target {target:>8.2f}, delta {delta:>+8.2f})  [{status}]  window=[{lo},{hi}]")

    score = score_cases(cases)
    print(f"  NormL1 = {score['normalized_l1']:.4f}  (AbsL1 = {score['absolute_l1']:.2f})")

print("\n" + "=" * 130)
print("Analysis:")
print("  - 'default' peak uses stored peak_window from simulation (Beta: theoretical 0.4*T_sub, Poisson: argmax)")
print("  - 'paper_peak' uses actual flow-count argmax for ALL distributions")
print("  - 'paired' = frameworks share randomness (fairer comparison, lower variance)")
print("  - 'unpaired' = independent randomness (current default)")
