"""Round 51 comparison: -132 dBm vs -128 dBm, 1000sf x 3 runs."""
import contextlib
import io
import json
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics, score_cases
from system_model_v3 import ChannelModel


def run_scenario(distribution, scenario, noise_dbm, num_subframes=1000,
                 eval_runs=3, seed=42, paired=True):
    devices = scenario_devices(scenario)
    np.random.seed(seed)
    sim = FullSimulationV4(
        num_devices=devices, num_subframes=num_subframes,
        distribution=distribution, scenario=scenario,
        t_sub=paper_t_sub(distribution, scenario),
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta", path_loss_exponent=4.0,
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
            num_runs=eval_runs, success_metric="deadline_satisfied",
            paired_framework_randomness=paired,
        )
    return improvement_metrics(results, "default", 5)


for noise in [-132.0, -130.0, -128.0]:
    cases = {}
    for case_idx, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
        metrics = run_scenario(dist, scen, noise, seed=42 + case_idx)
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        case_id = f"{dist}_{scen}"
        cases[case_id] = {"metric": metric_name, "value": value, "target": target}
        if "qualitative" in spec:
            cases[case_id]["qualitative"] = spec["qualitative"]
    score = score_cases(cases)
    bel = cases["beta_light"]["value"]
    beh = cases["beta_heavy"]["value"]
    pol = cases["poisson_light"]["value"]
    poh = cases["poisson_heavy"]["value"]
    print(f"noise={noise:>6.0f}  NormL1={score['normalized_l1']:.4f}  "
          f"BeL={bel:>6.1f}  BeH={beh:>6.1f}  PoL={pol:>6.1f}  PoH={poh:>6.1f}")
