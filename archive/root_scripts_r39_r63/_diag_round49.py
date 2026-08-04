"""Round 49 diagnostic: Flow-level statistics for Poisson light scenario.

Goal: Understand why PoL consistently overshoots (~14% vs target 8.68%)
regardless of noise/path loss configuration.
"""
import contextlib
import io
import numpy as np
from reproduction.fig67 import scenario_devices, paper_t_sub
from simulation_v4 import FullSimulationV4
from reproduction.scoring import improvement_metrics

# Test Poisson light with current config (d^-4 + total(-132))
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
if hasattr(sim, 'gb_framework'):
    sim.gb_framework.channel_model = sim.channel_model
if hasattr(sim, 'mcg_framework'):
    sim.mcg_framework.channel_model = sim.channel_model
if hasattr(sim, 'scg_framework'):
    sim.scg_framework.channel_model = sim.channel_model

with contextlib.redirect_stdout(io.StringIO()):
    results = sim.run_5g_side_comparison(
        num_runs=1,
        success_metric="deadline_satisfied",
        paired_framework_randomness=False,
    )

gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
scg = np.asarray(results.get("scg_avg", []), dtype=float)
flow_counts = np.asarray(results.get("flow_counts_avg", []), dtype=float)

print("=" * 80)
print("Poisson Light Diagnostic (d^-4 + total(-132), 200sf)")
print("=" * 80)
print(f"Total subframes: {len(gb)}")
print(f"Total flows arrived: {flow_counts.sum():.0f}")
print(f"Avg flows/sf: {flow_counts.mean():.2f}")
print(f"Peak flows/sf: {flow_counts.max():.0f}")
print()
print(f"GB-enhanced total success: {gb.sum():.0f} (avg {gb.mean():.2f}/sf)")
print(f"MCG-no-GB total success: {mcg.sum():.0f} (avg {mcg.mean():.2f}/sf)")
if len(scg) > 0:
    print(f"SCG total success: {scg.sum():.0f} (avg {scg.mean():.2f}/sf)")
print()
print(f"GB added (gb-mcg): {(gb-mcg).sum():.0f} (avg {(gb-mcg).mean():.2f}/sf)")
print(f"Overall improvement: {(gb.sum()-mcg.sum())/mcg.sum()*100:.2f}%")
print()

# Per-subframe breakdown
print("Per-subframe breakdown (first 20 sf):")
print(f"{'sf':>4} {'flows':>6} {'mcg':>6} {'gb':>6} {'delta':>6} {'gb_imp%':>8}")
for i in range(min(20, len(gb))):
    delta = gb[i] - mcg[i]
    imp = delta / mcg[i] * 100 if mcg[i] > 0 else 0
    print(f"{i:>4} {flow_counts[i]:>6.0f} {mcg[i]:>6.0f} {gb[i]:>6.0f} {delta:>6.0f} {imp:>8.1f}")

print()
# Check GB mechanism details
print("GB mechanism stats:")
if hasattr(sim, 'gb_framework'):
    fw = sim.gb_framework
    print(f"  GB capacity: {fw.params.gb_polling_ctus_per_reserved_slot * 6 * fw.params.num_rbs:.0f} flows/sf")
    print(f"  Polling: {fw.params.gb_polling_ctus_per_reserved_slot}")
    print(f"  Num RBs: {fw.params.num_rbs}")

# Check device distances and path loss
print()
print("Device distance distribution:")
devices = sim.devices
distances = [d.distance_to_bs for d in devices]
print(f"  Min: {min(distances):.1f} km")
print(f"  Max: {max(distances):.1f} km")
print(f"  Mean: {np.mean(distances):.3f} km")
print(f"  Median: {np.median(distances):.3f} km")

# Check path loss distribution
path_losses = [d.path_loss_linear for d in devices]
print(f"\nPath loss (linear gain) distribution:")
print(f"  Min: {min(path_losses):.2e}")
print(f"  Max: {max(path_losses):.2e}")
print(f"  Ratio max/min: {max(path_losses)/min(path_losses):.1f}")

# Check received power range
tx_power = sim.params.transmit_power_mw
print(f"\nTransmit power: {sim.params.transmit_power_dbm} dBm = {tx_power:.2f} mW")
print(f"Noise power: {sim.params.noise_power_dbm} dBm = {sim.params.noise_power_mw:.2e} mW")
print(f"SINR threshold: {sim.params.sinr_threshold_db} dB = {sim.params.sinr_threshold_linear:.4f}")

# Calculate expected SINR for min/max distance
for dist_km in [0.01, 0.1, 0.5, 1.0]:
    pl = sim.channel_model.calculate_path_loss(dist_km)
    cg = sim.channel_model.generate_channel_gain(1)[0]
    rp = sim.channel_model.calculate_received_power(tx_power, pl, cg)
    sinr = rp / sim.params.noise_power_mw
    sinr_db = 10 * np.log10(sinr) if sinr > 0 else -999
    print(f"  d={dist_km:>5.2f}km: path_gain={pl:.2e}, rx_power={rp:.2e}mW, SINR={sinr_db:.1f}dB (threshold={sim.params.sinr_threshold_db}dB)")
