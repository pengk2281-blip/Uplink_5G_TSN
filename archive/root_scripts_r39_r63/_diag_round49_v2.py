"""Round 49 diagnostic v2: Understand why MCG success rate is low in Poisson light."""
import contextlib
import io
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics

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
sim.params.noise_power_dbm = -132.0
sim.params.noise_power_mw = 10 ** (-132.0 / 10)
sim.params.gb_polling_ctus_per_reserved_slot = 4.0
sim.params.flow_type_probabilities = (0.3, 0.6, 0.1)
sim.params.ctu_allocation_mode = "shared"
from system_model_v3 import ChannelModel
sim.channel_model = ChannelModel(sim.params)
for fw_name in ['gb_framework', 'mcg_framework', 'scg_framework']:
    if hasattr(sim, fw_name):
        getattr(sim, fw_name).channel_model = sim.channel_model

# Run with bs_decoded metric to separate decoding from deadline
with contextlib.redirect_stdout(io.StringIO()):
    results_decoded = sim.run_5g_side_comparison(
        num_runs=1,
        success_metric="bs_decoded",
        paired_framework_randomness=True,
    )

np.random.seed(42)
sim2 = FullSimulationV4(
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
sim2.params.noise_power_dbm = -132.0
sim2.params.noise_power_mw = 10 ** (-132.0 / 10)
sim2.params.gb_polling_ctus_per_reserved_slot = 4.0
sim2.params.flow_type_probabilities = (0.3, 0.6, 0.1)
sim2.params.ctu_allocation_mode = "shared"
sim2.channel_model = ChannelModel(sim2.params)
for fw_name in ['gb_framework', 'mcg_framework', 'scg_framework']:
    if hasattr(sim2, fw_name):
        getattr(sim2, fw_name).channel_model = sim2.channel_model

with contextlib.redirect_stdout(io.StringIO()):
    results_deadline = sim2.run_5g_side_comparison(
        num_runs=1,
        success_metric="deadline_satisfied",
        paired_framework_randomness=True,
    )

gb_dec = np.asarray(results_decoded["gb_enhanced_avg"], dtype=float)
mcg_dec = np.asarray(results_decoded["mcg_no_gb_avg"], dtype=float)
gb_ded = np.asarray(results_deadline["gb_enhanced_avg"], dtype=float)
mcg_ded = np.asarray(results_deadline["mcg_no_gb_avg"], dtype=float)
flows = np.asarray(results_deadline.get("flow_counts_avg", []), dtype=float)

print("=" * 80)
print("Poisson Light Diagnostic: bs_decoded vs deadline_satisfied")
print("=" * 80)
print(f"Total flows: {flows.sum():.0f} (avg {flows.mean():.2f}/sf)")
print()
print(f"{'Metric':<25} {'GB-enhanced':>12} {'MCG-no-GB':>12} {'Delta':>8} {'Imp%':>8}")
print("-" * 65)
for label, gb, mcg in [("bs_decoded", gb_dec, mcg_dec), ("deadline_satisfied", gb_ded, mcg_ded)]:
    gb_sum = gb.sum()
    mcg_sum = mcg.sum()
    delta = gb_sum - mcg_sum
    imp = delta / mcg_sum * 100 if mcg_sum > 0 else 0
    print(f"{label:<25} {gb_sum:>12.0f} {mcg_sum:>12.0f} {delta:>8.0f} {imp:>8.2f}%")

print()
# GF success rate analysis
gf_decoded = mcg_dec.sum()  # MCG = GF only
gf_deadline = mcg_ded.sum()
total_flows = flows.sum()
print(f"GF decoded rate: {gf_decoded/total_flows*100:.1f}%")
print(f"GF deadline rate: {gf_deadline/total_flows*100:.1f}%")
print(f"Deadline attrition: {(gf_decoded-gf_deadline)/gf_decoded*100:.1f}% of decoded flows fail deadline")
print()

# Per-flow-type breakdown
print("Flow type configuration:")
for ft, fc in sim.params.flow_type_probabilities and [("ES", 0.3), ("CL", 0.6), ("LA", 0.1)] or []:
    print(f"  {ft}: {fc*100:.0f}%")

print()
print("Deadline analysis:")
print(f"  slot_duration_ms: {sim.params.slot_duration_ms}")
print(f"  ES deadline: 1.0 ms = {1.0/sim.params.slot_duration_ms:.1f} slots")
print(f"  CL deadline: 2.0 ms = {2.0/sim.params.slot_duration_ms:.1f} slots")
print(f"  LA deadline: 5.0 ms = {5.0/sim.params.slot_duration_ms:.1f} slots")

# Check if paired randomness helps
print()
print("Paired randomness comparison (first 10 sf):")
print(f"{'sf':>4} {'flows':>6} {'mcg_dec':>8} {'mcg_ded':>8} {'gb_dec':>8} {'gb_ded':>8}")
for i in range(min(10, len(gb_dec))):
    print(f"{i:>4} {flows[i]:>6.0f} {mcg_dec[i]:>8.0f} {mcg_ded[i]:>8.0f} {gb_dec[i]:>8.0f} {gb_ded[i]:>8.0f}")

# Distance and SINR analysis
print()
print("Device distance and SINR analysis:")
all_devices = []
for fw in [sim.gb_framework, sim.mcg_framework]:
    if hasattr(fw, 'devices') and fw.devices:
        all_devices = fw.devices
        break

if all_devices:
    distances = [d.distance_to_bs for d in all_devices]
    path_losses = [d.path_loss_linear for d in all_devices]
    print(f"  Devices: {len(all_devices)}")
    print(f"  Distance: min={min(distances):.4f}km, max={max(distances):.1f}km, mean={np.mean(distances):.3f}km")
    print(f"  Path gain: min={min(path_losses):.2e}, max={max(path_losses):.2e}")

    # Calculate SINR for each device (no interference)
    tx_power = sim.params.transmit_power_mw
    noise = sim.params.noise_power_mw
    sinr_threshold = sim.params.sinr_threshold_linear

    sinr_pass = 0
    sinr_fail = 0
    for d in all_devices:
        # Average channel gain |h|^2 = 1 (Rayleigh)
        rx_power = tx_power * 1.0 * d.path_loss_linear
        sinr = rx_power / noise
        if sinr >= sinr_threshold:
            sinr_pass += 1
        else:
            sinr_fail += 1

    print(f"  SINR pass (no interference): {sinr_pass}/{len(all_devices)} ({sinr_pass/len(all_devices)*100:.1f}%)")
    print(f"  SINR fail (no interference): {sinr_fail}/{len(all_devices)} ({sinr_fail/len(all_devices)*100:.1f}%)")

    # Distance cutoff for SINR threshold
    wavelength = sim.params.carrier_wavelength_m
    ref_gain = (wavelength / (4 * np.pi)) ** 2
    # SINR = P * |h|^2 * ref_gain / d^4 / noise >= threshold
    # With |h|^2 = 1: d^4 <= P * ref_gain / (noise * threshold)
    d_cutoff = (tx_power * ref_gain / (noise * sinr_threshold)) ** 0.25
    print(f"  SINR cutoff distance: {d_cutoff/1000:.3f} km (devices beyond this fail SINR)")
else:
    print("  No devices found in framework")
