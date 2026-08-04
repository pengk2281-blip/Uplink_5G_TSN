"""Round 48 sweep v2: properly apply path_loss_exponent and noise.

The issue with v1 was that make_sim_from_profile captures path_loss_exponent
at construction time. We need to pass it through the constructor.
"""
import contextlib
import io
import numpy as np
from reproduction.fig67 import paper_t_sub, scenario_devices, compare_targets
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics

# Configurations to test
configs = [
    # (path_loss_exponent, noise_power_dbm, description)
    (2.0, -132.0, "d^-2 + total(-132)"),
    (2.0, -115.43, "d^-2 + thermal(-115.43)"),
    (2.0, -100.0, "d^-2 + noise(-100)"),
    (2.0, -90.0, "d^-2 + noise(-90)"),
    (4.0, -132.0, "d^-4 + total(-132) [current]"),
    (4.0, -125.0, "d^-4 + noise(-125)"),
    (4.0, -120.0, "d^-4 + noise(-120)"),
    (4.0, -115.43, "d^-4 + thermal(-115.43)"),
    (3.0, -132.0, "d^-3 + total(-132)"),
    (3.0, -125.0, "d^-3 + noise(-125)"),
    (3.0, -120.0, "d^-3 + noise(-120)"),
]


def make_custom_sim(num_devices, num_subframes, distribution, scenario, t_sub,
                    path_exp, noise_dbm):
    """Create a simulation with custom path loss and noise."""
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
    # Override noise
    sim.params.noise_power_dbm = noise_dbm
    sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"
    # Re-initialize channel model with new params
    from system_model_v3 import ChannelModel
    sim.channel_model = ChannelModel(sim.params)
    # Re-initialize frameworks with new channel model
    if hasattr(sim, 'gb_framework'):
        sim.gb_framework.channel_model = sim.channel_model
    if hasattr(sim, 'mcg_framework'):
        sim.mcg_framework.channel_model = sim.channel_model
    if hasattr(sim, 'scg_framework'):
        sim.scg_framework.channel_model = sim.channel_model
    return sim


# Override the make_sim_from_profile function
import reproduction.fig67 as fig67_mod

results_table = []
for path_exp, noise_dbm, desc in configs:
    # Create a custom make_sim function for this config
    def custom_make_sim(num_devices, num_subframes, distribution, scenario, t_sub, profile_name, _pe=path_exp, _n=noise_dbm):
        return make_custom_sim(num_devices, num_subframes, distribution, scenario, t_sub, _pe, _n)

    original_make_sim = fig67_mod.make_sim_from_profile
    fig67_mod.make_sim_from_profile = custom_make_sim

    try:
        result = compare_targets(
            num_subframes=500,
            eval_runs=1,
            seed=42,
            quiet=True,
            track='static',
        )

        norm_l1 = result['score']['normalized_l1']
        cases = result['cases']

        row = {'desc': desc, 'norm_l1': norm_l1, 'BeH': '', 'PoH': '', 'BeL': '', 'PoL': ''}
        for case_id, case in cases.items():
            val = case['value']
            tgt = case['target']
            delta = val - tgt
            if case_id == 'beta_heavy':
                row['BeH'] = f"{val:.1f}({delta:+.1f})"
            elif case_id == 'poisson_heavy':
                row['PoH'] = f"{val:.1f}({delta:+.1f})"
            elif case_id == 'beta_light':
                row['BeL'] = f"{val:.1f}({delta:+.1f})"
            elif case_id == 'poisson_light':
                row['PoL'] = f"{val:.1f}({delta:+.1f})"

        results_table.append(row)
        print(f"{desc:30s} NormL1={norm_l1:.4f}  BeH={row['BeH']:15s}  PoH={row['PoH']:15s}  BeL={row['BeL']:15s}  PoL={row['PoL']:15s}")

    except Exception as e:
        print(f"{desc:30s} ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        fig67_mod.make_sim_from_profile = original_make_sim

print("\n" + "=" * 120)
print("Summary (sorted by NormL1, excluding qualitative BeH):")
print("=" * 120)
for row in sorted(results_table, key=lambda x: x['norm_l1']):
    print(f"{row['desc']:30s} NormL1={row['norm_l1']:.4f}  BeH={row['BeH']:15s}  PoH={row['PoH']:15s}  BeL={row['BeL']:15s}  PoL={row['PoL']:15s}")
