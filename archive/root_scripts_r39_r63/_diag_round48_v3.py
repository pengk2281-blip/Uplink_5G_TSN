"""Round 48 diagnostic v3: detailed GB stats."""
import contextlib
import io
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

        # Collect per-run stats
        all_stats = results.get("all_run_stats", [])
        gb_enhanced_stats = results.get("gb_enhanced_run_stats", [])

        print(f"=== {distribution}/{scenario} ===")
        if all_stats:
            # Aggregate stats across runs
            total_gf_success = 0
            total_gf_failed = 0
            total_gf_collision_failed = 0
            total_gf_sinr_failed = 0
            total_gb_candidate = 0
            total_gb_attempted = 0
            total_gb_success = 0
            total_gb_failed = 0
            total_flows = 0
            n_runs = 0
            for run_stats in all_stats:
                if not run_stats:
                    continue
                n_runs += 1
                # stats is per-subframe list
                for sf_stats in run_stats:
                    if not sf_stats:
                        continue
                    total_flows += sf_stats.get('total_flows', 0)
                    total_gf_success += sf_stats.get('gf_success', 0)
                    total_gf_failed += sf_stats.get('gf_failed', 0)
                    total_gf_collision_failed += sf_stats.get('gf_collision_failed', 0)
                    total_gf_sinr_failed += sf_stats.get('gf_sinr_failed', 0)
                    total_gb_candidate += sf_stats.get('gb_candidate_failed', 0)
                    total_gb_attempted += sf_stats.get('gb_attempted', 0)
                    total_gb_success += sf_stats.get('gb_success', 0)
                    total_gb_failed += sf_stats.get('gb_failed', 0)

            if n_runs > 0:
                n_sf = len(all_stats[0]) if all_stats else 1
                total_sf = n_runs * n_sf
                print(f"  Runs: {n_runs}, Subframes/run: {n_sf}")
                print(f"  Total flows/sf:        {total_flows/total_sf:.2f}")
                print(f"  GF success/sf:         {total_gf_success/total_sf:.2f}")
                print(f"  GF failed/sf:          {total_gf_failed/total_sf:.2f} (collision: {total_gf_collision_failed/total_sf:.2f}, sinr: {total_gf_sinr_failed/total_sf:.2f})")
                print(f"  GB candidate/sf:       {total_gb_candidate/total_sf:.2f}")
                print(f"  GB attempted/sf:       {total_gb_attempted/total_sf:.2f}")
                print(f"  GB success/sf:         {total_gb_success/total_sf:.2f}")
                print(f"  GB failed/sf:          {total_gb_failed/total_sf:.2f}")
                if total_gb_attempted > 0:
                    print(f"  GB success rate:       {total_gb_success/total_gb_attempted*100:.1f}%")
                if total_gf_failed > 0:
                    print(f"  GB candidate ratio:    {total_gb_candidate/total_gf_failed*100:.1f}% (of GF failures)")
        else:
            print("  No detailed stats available")
            print(f"  Available keys: {list(results.keys())}")
        print()
