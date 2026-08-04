"""Round 48 diagnostic v2: match evaluation parameters (1000sf, 3 runs)."""
import contextlib
import io
import json
import numpy as np
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE

np.random.seed(42)

for distribution in ["beta", "poisson"]:
    for scenario in ["light", "heavy"]:
        np.random.seed(42)
        sim = make_sim_from_profile(
            scenario_devices(scenario),
            1000,
            distribution,
            scenario,
            paper_t_sub(distribution, scenario),
            DEFAULT_FIG67_ASSUMPTION_PROFILE,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=3,
                success_metric="deadline_satisfied",
            )
        gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
        mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
        flow_counts = np.asarray(results.get("flow_counts_avg", []), dtype=float)
        peak_window = results.get("peak_window", (0, len(gb)))

        overall = (gb.sum() - mcg.sum()) / mcg.sum() * 100.0 if mcg.sum() > 0 else 0.0
        lo, hi = peak_window
        peak = (gb[lo:hi].mean() - mcg[lo:hi].mean()) / mcg[lo:hi].mean() * 100.0 if mcg[lo:hi].mean() > 0 else 0.0

        # Also compute peak using actual flow peak
        peak_idx = int(np.argmax(flow_counts)) if len(flow_counts) > 0 else 0
        lo2 = max(0, peak_idx - 5)
        hi2 = min(len(gb), peak_idx + 6)
        peak2 = (gb[lo2:hi2].mean() - mcg[lo2:hi2].mean()) / mcg[lo2:hi2].mean() * 100.0 if mcg[lo2:hi2].mean() > 0 else 0.0

        print(f"=== {distribution}/{scenario} ===")
        print(f"  Total flows/sf:    mean={flow_counts.mean():.2f}, peak={flow_counts.max():.0f}")
        print(f"  GB-enhanced/sf:    mean={gb.mean():.2f}, peak_win={gb[lo:hi].mean():.2f}, peak_flow={gb[lo2:hi2].mean():.2f}")
        print(f"  MCG-no-GB/sf:      mean={mcg.mean():.2f}, peak_win={mcg[lo:hi].mean():.2f}, peak_flow={mcg[lo2:hi2].mean():.2f}")
        print(f"  GB saves/sf:       mean={gb.mean()-mcg.mean():.2f}, peak_win={gb[lo:hi].mean()-mcg[lo:hi].mean():.2f}")
        print(f"  Peak window (stored): [{lo}, {hi})")
        print(f"  Peak window (flow):   [{lo2}, {hi2})  peak_idx={peak_idx}")
        print(f"  Overall improvement: {overall:.2f}%")
        print(f"  Peak improvement (stored): {peak:.2f}%")
        print(f"  Peak improvement (flow):   {peak2:.2f}%")
        print()
