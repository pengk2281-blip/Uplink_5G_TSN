"""Round 49 diagnostic v3: Verify noise power is correctly applied to frameworks.

Test: Run Poisson light with both -132 dBm and -115.43 dBm noise, compare GF success rates.
"""
import contextlib
import io
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from simulation_v4 import FullSimulationV4


def run_diagnostic(noise_dbm, label):
    np.random.seed(42)
    sim = FullSimulationV4(
        num_devices=scenario_devices("light"),
        num_subframes=200,
        distribution="poisson",
        scenario="light",
        t_sub=paper_t_sub("poisson", "light"),
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta",
        path_loss_exponent=4.0,
        gb_eligibility_model="paper_algorithm",
    )
    # Override noise BEFORE frameworks use it
    sim.params.noise_power_dbm = noise_dbm
    sim.params.noise_power_mw = 10 ** (noise_dbm / 10)
    sim.params.gb_polling_ctus_per_reserved_slot = 4.0
    sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
    sim.params.ctu_allocation_mode = "shared"

    # Check what noise the frameworks actually see
    fw = sim.frameworks
    for name, framework in fw.items():
        if hasattr(framework, 'channel_model') and framework.channel_model:
            actual_noise = framework.channel_model.params.noise_power_mw
            print(f"  {name}: channel_model.params.noise_power_mw = {actual_noise:.2e} ({10*np.log10(actual_noise):.1f} dBm)")
            break

    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=1,
            success_metric="bs_decoded",
            paired_framework_randomness=True,
        )

    gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
    mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
    flows = np.asarray(results.get("flow_counts_avg", []), dtype=float)

    total_flows = flows.sum()
    gf_success = mcg.sum()
    gb_added = (gb - mcg).sum()
    improvement = gb_added / gf_success * 100 if gf_success > 0 else 0

    print(f"  Total flows: {total_flows:.0f}")
    print(f"  GF success (MCG): {gf_success:.0f} ({gf_success/total_flows*100:.1f}%)")
    print(f"  GB added: {gb_added:.0f}")
    print(f"  Improvement: {improvement:.2f}%")
    print()
    return gf_success / total_flows * 100, improvement


print("=" * 80)
print("Noise Power Verification Test (d^-4, Poisson light, 200sf)")
print("=" * 80)

print("\nConfig 1: noise = -132 dBm (total, current)")
gf1, imp1 = run_diagnostic(-132.0, "total(-132)")

print("\nConfig 2: noise = -115.43 dBm (thermal)")
gf2, imp2 = run_diagnostic(-115.43, "thermal(-115.43)")

print("=" * 80)
print("Summary:")
print(f"  -132 dBm:    GF success = {gf1:.1f}%, improvement = {imp1:.2f}%")
print(f"  -115.43 dBm: GF success = {gf2:.1f}%, improvement = {imp2:.2f}%")
print(f"  GF success ratio: {gf1/gf2:.2f}x")
