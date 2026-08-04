"""Round 50 fast noise sweep: 5 noise values, 200sf, 1 run."""
import contextlib
import io
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics, score_cases
from system_model_v3 import ChannelModel


def run_one(noise_dbm, dist, scen, seed=42):
    np.random.seed(seed)
    sim = FullSimulationV4(
        num_devices=scenario_devices(scen), num_subframes=200,
        distribution=dist, scenario=scen,
        t_sub=paper_t_sub(dist, scen), e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta", path_loss_exponent=4.0,
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.noise_power_dbm = noise_dbm
    sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"
    sim.channel_model = ChannelModel(sim.params)
    for fw in ['gb_framework', 'mcg_framework', 'scg_framework']:
        if hasattr(sim, fw):
            getattr(sim, fw).channel_model = sim.channel_model
    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(num_runs=1, success_metric="deadline_satisfied",
                                              paired_framework_randomness=True)
    metrics = improvement_metrics(results, "default", 5)
    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
    flows = np.asarray(results.get("flow_counts_avg", []), dtype=float)
    return metrics, float(mcg.sum()/flows.sum()*100), float(gb.sum()/flows.sum()*100)


noise_values = [-135, -132, -128, -125, -120]
print("=" * 110)
print("Round 50 Fast Sweep: d^-4 + SIC + polling=4.0, 200sf x 1run")
print(f"{'noise':>8} {'NormL1':>7} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'BeL_GF':>7} {'PoL_GF':>7} {'PoH_GF':>7} {'PoH_GB':>7}")
print("-" * 110)

for noise in noise_values:
    cases = {}
    gf_rates = {}
    gb_rates = {}
    for idx, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
        metrics, gf_rate, gb_rate = run_one(noise, dist, scen, seed=42+idx)
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        cid = f"{dist}_{scen}"
        cases[cid] = {"metric": metric_name, "value": value, "target": target}
        if "qualitative" in spec:
            cases[cid]["qualitative"] = spec["qualitative"]
        gf_rates[cid] = gf_rate
        gb_rates[cid] = gb_rate
    score = score_cases(cases)
    bel = cases["beta_light"]["value"]
    beh = cases["beta_heavy"]["value"]
    pol = cases["poisson_light"]["value"]
    poh = cases["poisson_heavy"]["value"]
    print(f"{noise:>8} {score['normalized_l1']:>7.4f} {bel:>7.1f} {beh:>7.1f} {pol:>7.1f} {poh:>7.1f} "
          f"{gf_rates['beta_light']:>7.1f} {gf_rates['poisson_light']:>7.1f} {gf_rates['poisson_heavy']:>7.1f} {gb_rates['poisson_heavy']:>7.1f}")

print("\nDone.")
