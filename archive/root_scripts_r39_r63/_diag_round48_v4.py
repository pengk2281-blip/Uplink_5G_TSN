"""Round 48 diagnostic v4: access internal simulation stats."""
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

        print(f"=== {distribution}/{scenario} ===")
        diag = results.get("diagnostics", {})
        if diag:
            print(f"  Diagnostics keys: {list(diag.keys())}")
            # Print first few entries
            for k, v in list(diag.items())[:5]:
                if isinstance(v, (list, dict)):
                    if isinstance(v, list) and len(v) > 0:
                        print(f"  {k}: type={type(v).__name__}, len={len(v)}, first={v[0] if len(v)>0 else None}")
                    elif isinstance(v, dict):
                        print(f"  {k}: {json.dumps(v, indent=2, default=str)[:500]}")
                else:
                    print(f"  {k}: {v}")
        else:
            print("  No diagnostics")

        # Check run_peak_improvements and run_overall_improvements
        peak_imp = results.get("run_peak_improvements", [])
        overall_imp = results.get("run_overall_improvements", [])
        print(f"  Run peak improvements: {peak_imp}")
        print(f"  Run overall improvements: {overall_imp}")
        print(f"  Peak subframe: {results.get('peak_subframe', 'N/A')}")
        print(f"  Peak window: {results.get('peak_window', 'N/A')}")
        print()
