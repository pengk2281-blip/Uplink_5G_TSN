"""Round 48 sweep: path_loss_exponent x noise_power_dbm combinations.

Tests paper-faithful configurations:
- d^-2 (FSPL, paper L846 "FSPL model") with various noise levels
- d^-4 (eta=2, urban macro ref [31]) with various noise levels
- Physical thermal noise: -174 dBm/Hz * 720 kHz = -115.43 dBm
- PSD interpretation: -132 dBm/Hz * 720 kHz = -73.43 dBm
- Total noise interpretation: -132 dBm (current)
"""
import contextlib
import io
import sys
import numpy as np
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices, compare_targets
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE, PAPER_TARGETS

# Configurations to test
configs = [
    # (path_loss_exponent, noise_power_dbm, description)
    (2.0, -132.0, "d^-2 + total(-132)"),
    (2.0, -115.43, "d^-2 + thermal(-115.43)"),
    (2.0, -73.43, "d^-2 + PSD(-73.43)"),
    (4.0, -132.0, "d^-4 + total(-132) [current]"),
    (4.0, -115.43, "d^-4 + thermal(-115.43)"),
    (4.0, -73.43, "d^-4 + PSD(-73.43)"),
    (3.0, -132.0, "d^-3 + total(-132)"),
    (3.0, -115.43, "d^-3 + thermal(-115.43)"),
]

# Override assumptions profile for each config
import reproduction.assumptions as assumptions

original_metadata = assumptions.fig67_profile_metadata

results_table = []
for path_exp, noise_dbm, desc in configs:
    # Create a custom profile by monkey-patching
    def make_custom_profile(base_profile_name="paper_public"):
        meta = original_metadata(base_profile_name)
        meta["path_loss_exponent"] = path_exp
        # Also override noise in the profile metadata
        return meta

    # Monkey-patch the profile function
    assumptions.fig67_profile_metadata = make_custom_profile

    # Also need to override noise in SystemParameters
    import system_model_v3
    original_noise = system_model_v3.SystemParameters.noise_power_dbm
    system_model_v3.SystemParameters.noise_power_dbm = noise_dbm

    try:
        # Override make_sim_from_profile to set noise
        original_make_sim = None
        from reproduction import fig67 as fig67_mod
        original_make_sim = fig67_mod.make_sim_from_profile

        def custom_make_sim(num_devices, num_subframes, distribution, scenario, t_sub, profile_name):
            sim = original_make_sim(num_devices, num_subframes, distribution, scenario, t_sub, profile_name)
            sim.params.path_loss_exponent = path_exp
            sim.params.noise_power_dbm = noise_dbm
            # Recalculate derived parameters
            sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
            # Re-init channel model
            from system_model_v3 import ChannelModel
            sim.channel_model = ChannelModel(sim.params)
            return sim

        fig67_mod.make_sim_from_profile = custom_make_sim

        # Run evaluation with 500sf, 1 run for speed
        result = compare_targets(
            num_subframes=500,
            eval_runs=1,
            seed=42,
            quiet=True,
            track='static',
        )

        norm_l1 = result['score']['normalized_l1']
        abs_l1 = result['score']['absolute_l1']
        cases = result['cases']

        row = {
            'desc': desc,
            'path_exp': path_exp,
            'noise': noise_dbm,
            'norm_l1': norm_l1,
            'abs_l1': abs_l1,
            'BeH': None,
            'PoH': None,
            'BeL': None,
            'PoL': None,
        }
        for case_id, case in cases.items():
            val = case['value']
            tgt = case['target']
            delta = val - tgt
            if case_id == 'beta_heavy':
                row['BeH'] = f"{val:.1f}/{tgt:.0f}({delta:+.1f})"
            elif case_id == 'poisson_heavy':
                row['PoH'] = f"{val:.1f}/{tgt:.1f}({delta:+.1f})"
            elif case_id == 'beta_light':
                row['BeL'] = f"{val:.1f}/{tgt:.2f}({delta:+.2f})"
            elif case_id == 'poisson_light':
                row['PoL'] = f"{val:.1f}/{tgt:.2f}({delta:+.2f})"

        results_table.append(row)
        print(f"{desc:30s} NormL1={norm_l1:.4f}  BeH={row['BeH']:20s}  PoH={row['PoH']:20s}  BeL={row['BeL']:20s}  PoL={row['PoL']:20s}")

    except Exception as e:
        print(f"{desc:30s} ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Restore
        assumptions.fig67_profile_metadata = original_metadata
        system_model_v3.SystemParameters.noise_power_dbm = original_noise
        fig67_mod.make_sim_from_profile = original_make_sim

print("\n" + "=" * 120)
print("Summary (sorted by NormL1):")
print("=" * 120)
for row in sorted(results_table, key=lambda x: x['norm_l1']):
    print(f"{row['desc']:30s} NormL1={row['norm_l1']:.4f}  BeH={row['BeH']:20s}  PoH={row['PoH']:20s}  BeL={row['BeL']:20s}  PoL={row['PoL']:20s}")
