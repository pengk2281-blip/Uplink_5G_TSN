"""Diagnostic: Poisson heavy improvement ratio breakdown.

Runs Poisson heavy scenario and prints detailed statistics to identify
the root cause of the PoH overshoot (50.24% vs target 40.13%).
"""
from __future__ import annotations
import sys
import json
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from reproduction.fig67 import make_sim_from_profile, scenario_devices, paper_t_sub


def main():
    print("=" * 80)
    print("PoH Diagnostic: Improvement ratio breakdown")
    print("=" * 80)

    np.random.seed(42)
    sim = make_sim_from_profile(
        scenario_devices("heavy"),
        num_subframes=200,  # shorter run for diagnostic
        distribution="poisson",
        scenario="heavy",
        t_sub=paper_t_sub("poisson", "heavy"),
    )

    print(f"Devices: {sim.num_devices}, Subframes: {sim.num_subframes}")
    print(f"Path loss exponent: {sim.params.path_loss_exponent}")
    print(f"Noise power: {sim.params.noise_power_dbm} dBm ({sim.params.noise_power_mw:.4e} mW)")
    print(f"GB polling: {sim.params.gb_polling_ctus_per_reserved_slot}")
    print(f"CTU allocation: {sim.params.ctu_allocation_mode}")
    print(f"SINR threshold: {sim.params.sinr_threshold_db} dB")
    print()

    # Run one comparison
    print("Running 5G side comparison (200sf, 1 run)...")
    results = sim.run_5g_side_comparison(num_runs=1, success_metric="deadline_satisfied")

    # Print results structure
    print(f"\nResult keys: {list(results.keys())}")

    # Look for per-subframe data
    for key in results:
        val = results[key]
        if isinstance(val, dict):
            print(f"\n{key} sub-keys: {list(val.keys())}")
        elif isinstance(val, (list, np.ndarray)):
            print(f"\n{key}: type={type(val).__name__}, len={len(val)}")
            if len(val) > 0:
                print(f"  First 5: {val[:5]}")
        else:
            print(f"\n{key}: {val}")

    # Compute improvement metrics
    from reproduction.scoring import improvement_metrics
    metrics = improvement_metrics(results)
    print(f"\nImprovement metrics: {json.dumps(metrics, indent=2, default=str)}")

    # Try to extract per-subframe success counts
    print("\n" + "=" * 80)
    print("Per-subframe analysis:")
    print("=" * 80)

    # Look for mcg_success, gb_success, scg_success arrays
    for prefix in ["mcg", "gb_enhanced", "scg"]:
        for suffix in ["success", "suc", "flows", "decoded"]:
            key = f"{prefix}_{suffix}"
            if key in results:
                arr = np.array(results[key])
                print(f"\n{key}: mean={np.mean(arr):.2f}, sum={np.sum(arr):.0f}, max={np.max(arr):.0f}")
                print(f"  First 10: {arr[:10]}")

    # Also check if results has nested structure
    if "gb_enhanced" in results and isinstance(results["gb_enhanced"], dict):
        gb = results["gb_enhanced"]
        mcg = results.get("mcg", {})
        print(f"\nGB-enhanced keys: {list(gb.keys())}")
        print(f"MCG keys: {list(mcg.keys())}")

        for key in gb:
            if isinstance(gb[key], (list, np.ndarray)) and isinstance(mcg.get(key), (list, np.ndarray)):
                gb_arr = np.array(gb[key])
                mcg_arr = np.array(mcg[key])
                if len(gb_arr) > 0 and len(mcg_arr) > 0:
                    print(f"\n{key}:")
                    print(f"  MCG: mean={np.mean(mcg_arr):.2f}, sum={np.sum(mcg_arr):.0f}")
                    print(f"  GB:  mean={np.mean(gb_arr):.2f}, sum={np.sum(gb_arr):.0f}")
                    diff = gb_arr - mcg_arr
                    print(f"  Diff: mean={np.mean(diff):.2f}, sum={np.sum(diff):.0f}")
                    ratio = np.sum(gb_arr) / max(1, np.sum(mcg_arr))
                    print(f"  Ratio: {ratio:.4f} = {(ratio-1)*100:.2f}%")

    # Check per-subframe flow counts
    print("\n" + "=" * 80)
    print("Flow generation statistics:")
    print("=" * 80)

    # Re-run with detailed tracking
    np.random.seed(42)
    sim2 = make_sim_from_profile(
        scenario_devices("heavy"),
        num_subframes=200,
        distribution="poisson",
        scenario="heavy",
        t_sub=paper_t_sub("poisson", "heavy"),
    )

    # Track flow statistics
    flow_counts = []
    gf_success_counts = []
    gb_success_counts = []
    gb_eligible_counts = []
    gb_capacity_counts = []

    # Run simulation step by step if possible
    try:
        # Try to get per-subframe data from the simulation
        sim2.initialize()
        for sf in range(min(200, sim2.num_subframes)):
            flows = sim2.generate_flows(sf)
            flow_counts.append(len(flows))

        flow_counts = np.array(flow_counts)
        print(f"Flows per subframe: mean={np.mean(flow_counts):.2f}, "
              f"std={np.std(flow_counts):.2f}, min={np.min(flow_counts)}, max={np.max(flow_counts)}")
        print(f"Total flows: {np.sum(flow_counts)}")
        print(f"Expected w: {sim2.num_devices / sim2.t_sub}")
    except Exception as e:
        print(f"Step-by-step simulation not available: {e}")
        print("Using comparison results only.")

    print("\n" + "=" * 80)
    print("Summary:")
    print("=" * 80)
    print(f"Target: PoH overall improvement = 40.13%")
    print(f"Actual: {metrics.get('overall', 'N/A'):.2f}%")
    print(f"Delta: {metrics.get('overall', 0) - 40.13:+.2f}pp")


if __name__ == "__main__":
    main()
