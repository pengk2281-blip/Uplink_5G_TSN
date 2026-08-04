"""Round 48 diagnostic: understand light scenario overshoot root cause."""
import contextlib
import io
import numpy as np
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE

np.random.seed(42)

for distribution in ["beta", "poisson"]:
    for scenario in ["light", "heavy"]:
        sim = make_sim_from_profile(
            scenario_devices(scenario),
            200,
            distribution,
            scenario,
            paper_t_sub(distribution, scenario),
            DEFAULT_FIG67_ASSUMPTION_PROFILE,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1,
                success_metric="deadline_satisfied",
            )
        gb = np.asarray(results["gb_enhanced_avg"], dtype=float)
        mcg = np.asarray(results["mcg_no_gb_avg"], dtype=float)
        scg = np.asarray(results.get("scg_avg", []), dtype=float)
        flow_counts = np.asarray(results.get("flow_counts_avg", []), dtype=float)

        overall = (gb.sum() - mcg.sum()) / mcg.sum() * 100.0 if mcg.sum() > 0 else 0.0
        peak_idx = int(np.argmax(flow_counts)) if len(flow_counts) > 0 else 0
        lo = max(0, peak_idx - 5)
        hi = min(len(gb), peak_idx + 6)
        peak = (gb[lo:hi].mean() - mcg[lo:hi].mean()) / mcg[lo:hi].mean() * 100.0 if mcg[lo:hi].mean() > 0 else 0.0

        print(f"=== {distribution}/{scenario} ===")
        print(f"  Total flows/sf:    mean={flow_counts.mean():.2f}, peak={flow_counts.max():.0f}")
        print(f"  GB-enhanced/sf:    mean={gb.mean():.2f}, peak={gb[lo:hi].mean():.2f}")
        print(f"  MCG-no-GB/sf:      mean={mcg.mean():.2f}, peak={mcg[lo:hi].mean():.2f}")
        if len(scg) > 0:
            print(f"  SCG/sf:            mean={scg.mean():.2f}")
        print(f"  GB saves/sf:       mean={gb.mean()-mcg.mean():.2f}, peak={gb[lo:hi].mean()-mcg[lo:hi].mean():.2f}")
        print(f"  Overall improvement: {overall:.2f}%")
        print(f"  Peak improvement:    {peak:.2f}%")
        print(f"  GB/MCG ratio (peak): {(gb[lo:hi].mean()-mcg[lo:hi].mean())/mcg[lo:hi].mean()*100:.2f}%")
        print()
