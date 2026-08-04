"""Round 50 noise sweep: Find optimal noise value with d^-4 path loss.

Tests noise values from -140 to -115 dBm with both 'default' and 'paper_peak' modes.
Goal: minimize NormL1 while keeping BeH close to 100%.
"""
import contextlib
import io
import json
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics, score_cases
from system_model_v3 import ChannelModel


def run_scenario(distribution, scenario, noise_dbm, num_subframes=500, eval_runs=2,
                 seed=42, peak_mode="default", paired=True):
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
    sim.params.noise_power_dbm = noise_dbm
    sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"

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

    metrics = improvement_metrics(results, peak_mode, 5)
    return metrics, results


def eval_config(noise_dbm, peak_mode, num_subframes=500, eval_runs=2):
    cases = {}
    details = {}
    for case_idx, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
        metrics, results = run_scenario(
            dist, scen, noise_dbm, num_subframes=num_subframes, eval_runs=eval_runs,
            seed=42 + case_idx, peak_mode=peak_mode,
        )
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])

        case_id = f"{dist}_{scen}"
        cases[case_id] = {"metric": metric_name, "value": value, "target": target}
        if "qualitative" in spec:
            cases[case_id]["qualitative"] = spec["qualitative"]

        # Extract GF/GB rates
        gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
        mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
        flows = np.asarray(results.get("flow_counts_avg", []), dtype=float)
        details[case_id] = {
            "gf_success": float(mcg.sum()),
            "gb_success": float(gb.sum()),
            "total_flows": float(flows.sum()),
            "gf_rate": float(mcg.sum() / flows.sum() * 100) if flows.sum() > 0 else 0,
            "gb_rate": float(gb.sum() / flows.sum() * 100) if flows.sum() > 0 else 0,
        }

    score = score_cases(cases)
    return score, cases, details


# Noise sweep
noise_values = [-140, -135, -132, -130, -128, -125, -122, -120, -118, -115]
peak_modes = ["default", "paper_peak"]

print("=" * 120)
print("Round 50 Noise Sweep: d^-4 + SIC + polling=4.0, varying noise")
print("Paper: N0 is PSD (Eq.9), Table III = -132 dBm (interpretation: total per-RB noise)")
print("Physical thermal: -115.43 dBm (290K, 720kHz, NF=0)")
print("=" * 120)

all_results = {}
for peak_mode in peak_modes:
    print(f"\n{'=' * 120}")
    print(f"Peak mode: {peak_mode}")
    print(f"{'=' * 120}")
    print(f"{'noise(dBm)':>10} {'NormL1':>8} {'BeL':>8} {'BeH':>8} {'PoL':>8} {'PoH':>8} "
          f"{'BeL_GF%':>8} {'PoL_GF%':>8} {'PoH_GF%':>8} {'PoH_GB%':>8}")
    print("-" * 120)

    for noise in noise_values:
        score, cases, details = eval_config(noise, peak_mode, num_subframes=500, eval_runs=2)
        key = f"noise_{noise}_{peak_mode}"
        all_results[key] = {
            "noise": noise, "peak_mode": peak_mode, "score": score, "cases": cases, "details": details
        }

        bel = cases["beta_light"]["value"]
        beh = cases["beta_heavy"]["value"]
        pol = cases["poisson_light"]["value"]
        poh = cases["poisson_heavy"]["value"]
        bel_gf = details["beta_light"]["gf_rate"]
        pol_gf = details["poisson_light"]["gf_rate"]
        poh_gf = details["poisson_heavy"]["gf_rate"]
        poh_gb = details["poisson_heavy"]["gb_rate"]

        print(f"{noise:>10} {score['normalized_l1']:>8.4f} {bel:>8.2f} {beh:>8.2f} {pol:>8.2f} {poh:>8.2f} "
              f"{bel_gf:>8.1f} {pol_gf:>8.1f} {poh_gf:>8.1f} {poh_gb:>8.1f}")

# Find best
print(f"\n{'=' * 120}")
print("BEST CONFIGURATIONS (lowest NormL1):")
print("=" * 120)
sorted_results = sorted(all_results.items(), key=lambda x: x[1]["score"]["normalized_l1"])
for i, (key, data) in enumerate(sorted_results[:5]):
    score = data["score"]
    cases = data["cases"]
    case_str = "  ".join([f"{cid}={cases[cid]['value']:.1f}" for cid in ["beta_light", "beta_heavy", "poisson_light", "poisson_heavy"]])
    print(f"  {i+1}. NormL1={score['normalized_l1']:.4f}  noise={data['noise']}  peak={data['peak_mode']}")
    print(f"     {case_str}")

# Save
with open("_sweep_round50_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nResults saved to _sweep_round50_results.json")
