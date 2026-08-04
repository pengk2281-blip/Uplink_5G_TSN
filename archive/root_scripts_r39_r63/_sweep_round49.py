"""Round 49 sweep: Test paper-faithful configurations with current SIC code.

Paper public technical methods:
- L845-846: "free space path-loss (FSPL) model" -> d^-2 (eta=1)
- L926-927: N0 is "unilateral power spectral density" -> B_RB x N0 (total noise)
- L1953-1954: "in each stage, the BS decodes with SIC decoding" -> SIC for both GF and GB

Configurations to test:
1. d^-2 (FSPL) + thermal(-115.43)  -- MOST paper-faithful (FSPL + physical PSD)
2. d^-2 (FSPL) + total(-132)       -- FSPL + prior team's noise interpretation
3. d^-4 (urban) + total(-132)      -- current config (best empirical)
4. d^-4 (urban) + thermal(-115.43) -- urban macro + physical noise
5. d^-3 + total(-132)              -- intermediate (sweep found best in R48)
6. d^-3 + thermal(-115.43)         -- intermediate + physical noise
"""
import contextlib
import io
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE, PAPER_TARGETS
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics, score_cases

configs = [
    (2.0, -115.43, "d^-2 + thermal(-115.43)  [MOST paper-faithful: FSPL + PSD]"),
    (2.0, -132.0,  "d^-2 + total(-132)       [FSPL + prior team noise]"),
    (3.0, -132.0,  "d^-3 + total(-132)       [intermediate]"),
    (3.0, -115.43, "d^-3 + thermal(-115.43)  [intermediate + physical]"),
    (4.0, -132.0,  "d^-4 + total(-132)       [current config]"),
    (4.0, -115.43, "d^-4 + thermal(-115.43)  [urban + physical]"),
]


def make_custom_sim(num_devices, num_subframes, distribution, scenario, t_sub,
                    path_exp, noise_dbm):
    sim = FullSimulationV4(
        num_devices=num_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=t_sub,
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta",
        path_loss_exponent=path_exp,
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.noise_power_dbm = noise_dbm
    sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"
    from system_model_v3 import ChannelModel
    sim.channel_model = ChannelModel(sim.params)
    if hasattr(sim, 'gb_framework'):
        sim.gb_framework.channel_model = sim.channel_model
    if hasattr(sim, 'mcg_framework'):
        sim.mcg_framework.channel_model = sim.channel_model
    if hasattr(sim, 'scg_framework'):
        sim.scg_framework.channel_model = sim.channel_model
    return sim


def run_one_config(path_exp, noise_dbm, num_subframes=500, eval_runs=2, seed=42):
    """Run all 4 Fig.6/7 scenarios for one config."""
    cases = {}
    for case_idx, ((dist, scen), spec) in enumerate(PAPER_TARGETS.items()):
        np.random.seed(seed + case_idx)
        sim = make_custom_sim(
            scenario_devices(scen), num_subframes, dist, scen,
            paper_t_sub(dist, scen), path_exp, noise_dbm
        )
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=eval_runs,
                success_metric="deadline_satisfied",
                paired_framework_randomness=False,
            )
        metrics = improvement_metrics(results, "default", 5)
        metric_name = str(spec["metric"])
        target = float(spec["target"])
        value = float(metrics[metric_name])
        cases[f"{dist}_{scen}"] = {
            "metric": metric_name,
            "value": value,
            "target": target,
            "abs_error": abs(value - target),
        }
    score = score_cases(cases)
    return cases, score


print("=" * 130)
print("Round 49 Sweep: Paper-faithful configurations with SIC decoding")
print("Paper: L845-846 'FSPL model', L926-927 'N0 is PSD', L1953-1954 'SIC in each stage'")
print("=" * 130)

all_results = []
for path_exp, noise_dbm, desc in configs:
    try:
        cases, score = run_one_config(path_exp, noise_dbm)
        norm_l1 = score['normalized_l1']
        abs_l1 = score['absolute_l1']

        beh = cases.get('beta_heavy', {})
        poh = cases.get('poisson_heavy', {})
        bel = cases.get('beta_light', {})
        pol = cases.get('poisson_light', {})

        beh_str = f"{beh.get('value',0):.1f}({beh.get('value',0)-beh.get('target',0):+.1f})"
        poh_str = f"{poh.get('value',0):.1f}({poh.get('value',0)-poh.get('target',0):+.1f})"
        bel_str = f"{bel.get('value',0):.1f}({bel.get('value',0)-bel.get('target',0):+.1f})"
        pol_str = f"{pol.get('value',0):.1f}({pol.get('value',0)-pol.get('target',0):+.1f})"

        all_results.append((norm_l1, desc, beh_str, poh_str, bel_str, pol_str))
        print(f"{desc:55s}  NormL1={norm_l1:.4f}  BeH={beh_str:15s}  PoH={poh_str:15s}  BeL={bel_str:15s}  PoL={pol_str:15s}")
    except Exception as e:
        print(f"{desc:55s}  ERROR: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 130)
print("Summary (sorted by NormL1, excluding qualitative BeH):")
print("=" * 130)
for norm_l1, desc, beh_str, poh_str, bel_str, pol_str in sorted(all_results, key=lambda x: x[0]):
    print(f"{desc:55s}  NormL1={norm_l1:.4f}  BeH={beh_str:15s}  PoH={poh_str:15s}  BeL={bel_str:15s}  PoL={pol_str:15s}")
