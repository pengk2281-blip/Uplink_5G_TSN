"""Diagnose actual N_GB values chosen by retrained agents during evaluation.

Hooks into project_cg_action_configs to record the projected N_GB per CG
per subframe, then reports the distribution.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import List, Dict

import mcg_gf_noma_v3 as mcg_mod
from mcg_gf_noma_v3 import project_cg_action_configs as _orig_project
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from simulation_v4 import FullSimulationV4
from cmappo_v3 import CMAPPOAgent, PPOConfig


# Recorded N_GB choices: scenario -> list of (sum_ngb, per_cg_ngb)
RECORDED: Dict[str, List] = defaultdict(list)
ORIGINAL_PROJECT = _orig_project


def _instrumented_project(params, frame_structure, action_dicts, projection_mode="paper_dynamic_repetition"):
    """Wrap the original projection to record N_GB choices."""
    projected = ORIGINAL_PROJECT(params, frame_structure, action_dicts, projection_mode)
    per_cg = [p["reserved_ctu_slots"] for p in projected]
    RECORDED["_current"].append((sum(per_cg), per_cg))
    return projected


def run_one(scenario: str, distribution: str, num_subframes: int = 200):
    """Run a short simulation and record N_GB choices."""
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        num_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    model_path = Path(f"models/cmappo_{scenario}_{distribution}.pt")
    if not model_path.exists():
        print(f"  model not found: {model_path}")
        return

    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))

    # Patch the project function used by the framework
    RECORDED["_current"] = []
    original_func = mcg_mod.project_cg_action_configs
    mcg_mod.project_cg_action_configs = _instrumented_project
    try:
        # Also patch in the framework module's namespace
        for cls_name in ["GBEnhancedMCGGFNOMA", "MCGGFNOMANoGB"]:
            cls = getattr(mcg_mod, cls_name, None)
            if cls is None:
                continue
            # The framework calls project_cg_action_configs from its module
            # Patching mcg_mod.project_cg_action_configs should suffice
            pass

        raw = sim.run_5g_side_comparison_with_agent(agent, num_runs=1)
    finally:
        mcg_mod.project_cg_action_configs = original_func

    # Analyze
    records = RECORDED["_current"]
    if not records:
        print(f"  {scenario}/{distribution}: NO N_GB records (patching failed)")
        return

    sums = [r[0] for r in records]
    per_cg = np.array([r[1] for r in records])

    print(f"\n--- {scenario}/{distribution} ({len(records)} subframes) ---")
    print(f"  Sum N_GB: mean={np.mean(sums):.2f}, min={min(sums)}, max={max(sums)}, std={np.std(sums):.2f}")
    print(f"  Paper Fig.3 static sum = 6 (0+1+2+3)")
    print(f"  Per-CG mean: CG0={per_cg[:,0].mean():.2f}, CG1={per_cg[:,1].mean():.2f}, "
          f"CG2={per_cg[:,2].mean():.2f}, CG3={per_cg[:,3].mean():.2f}")
    print(f"  Per-CG max:  CG0={per_cg[:,0].max()}, CG1={per_cg[:,1].max()}, "
          f"CG2={per_cg[:,2].max()}, CG3={per_cg[:,3].max()}")

    # Distribution of sum
    from collections import Counter
    sum_dist = Counter(sums)
    print(f"  Sum distribution: {dict(sorted(sum_dist.items()))}")

    # GB vs MCG improvement
    gb = np.array(raw["gb_enhanced_avg"])
    mcg = np.array(raw["mcg_no_gb_avg"])
    imp = (gb.sum() - mcg.sum()) / mcg.sum() * 100
    print(f"  GB vs MCG improvement: {imp:.2f}% (overall)")


if __name__ == "__main__":
    print("=" * 80)
    print("N_GB Choices Diagnostic (retrained agents, absolute state eval)")
    print("=" * 80)
    for scenario in ["light", "heavy"]:
        for distribution in ["beta", "poisson"]:
            run_one(scenario, distribution, num_subframes=200)
