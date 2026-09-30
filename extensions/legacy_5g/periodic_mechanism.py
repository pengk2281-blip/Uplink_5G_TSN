"""Periodic-traffic mechanism — formal module (D8, roadmap §5.2 D5-D8).

Status: D8 landing (2026-09-03).  Purpose: single reproducible entry point
for the "period-aware MCG configuration" mechanism (stagger + realloc,
D5/R157), used by the E4 phi-scan and the full-scenario comparison matrix
(roadmap §5.2 D9-D12).  The evidence-producing probes remain the source of
truth (R157: extensions/legacy_5g/tools/perturb_d5_period_reservation.py; R155:
extensions/legacy_5g/tools/perturb_c_mixed.py; R158/D6: extensions/legacy_5g/tools/perturb_d6_mixed_retrain.py;
R159/D7-A: extensions/legacy_5g/tools/perturb_d7_mech_policy_combo.py).  This module is a thin,
stable API over those verified implementations so downstream matrix scripts
do not re-implement mechanism logic.

Design constraints (from R157/R159 findings, registered in
reproduction/assumptions.py):
  - stagger (class-staggered periodic slots ES/CL/LA -> slot 0/1/2) is a
    FLOW-GENERATOR-level lever: never conflicts with the CMA-PPO N_CTU
    action space (R159).  Valid on both static and agent tracks.
  - realloc (per-CG GF CTU budget by realised demand, sum=64) is a
    STATIC-track lever only: on the agent track the per-subframe N_CTU
    action overwrites cg_configs every subframe (R159), i.e. the policy
    implements dynamic realloc itself.  Do NOT apply static realloc to an
    agent-track env.
  - partition (per-class reserved CTU pool) is NEGATIVE after budget
    alignment (R157: SRP 66.2%/45.1% < SRp 80.7%/49.9%) — not exposed
    as a recommended lever; kept only for factor-completeness.
  - identity anchor: static SRp heavy_beta/heavy_poisson @ phi=0.75, 300sf
    must equal R157 log cells (gb 4937 / 5139, recovery 80.7% / 49.9%).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extensions.legacy_5g.paths import tool_path
import numpy as np  # noqa: E402

from reproduction import fig67  # noqa: E402


def _load_probe(name: str, filename: str):
    """Load a extensions/legacy_5g/tools/ probe module by file path (extensions/legacy_5g/tools/ is not a package)."""
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_pcm = _load_probe("perturb_c_mixed_probe", "perturb_c_mixed.py")
_d5 = _load_probe("perturb_d5_probe", "perturb_d5_period_reservation.py")
_d6 = _load_probe("perturb_d6_probe", "perturb_d6_mixed_retrain.py")
_d7 = _load_probe("perturb_d7_probe", "perturb_d7_mech_policy_combo.py")

# --- R155: budget-conserving periodic+event mixed generator (base) ---
MixedFlowGenerator = _pcm.MixedFlowGenerator
PERIOD_TO_TYPE = _pcm.PERIOD_TO_TYPE

# --- R157/D5: stagger-capable mixed generator + static-track mechanism ---
PeriodicMixedFlowGenerator = _d5.D5MixedFlowGenerator
SLOT_BY_PERIOD = _d5.D5MixedFlowGenerator.SLOT_BY_PERIOD

#: R157 identity anchors (static track, phi=0.75, 300sf, bs_decoded)
R157_GB = _d5.R155_GB_BASE  # phi=0.75 static baseline per scenario
R157_GB_PHI0 = _d5.R155_GB_PHI0  # phi=0 (event-only) static baseline
R157_SRP_GB = {  # best static mechanism cell (stagger+realloc)
    "heavy_beta": 4937.0,
    "heavy_poisson": 5139.0,
}
R157_SRP_RECOVERY = {
    "heavy_beta": 80.7,
    "heavy_poisson": 49.9,
}


def periodic_schedule_config(sim, stagger: bool, realloc: bool,
                             partition: bool = False):
    """Compute (partition_cuts, ctu_counts, n_periodic) for a built sim
    whose flow_generator is a PeriodicMixedFlowGenerator (R157
    _mechanism_config).  stagger/realloc/partition semantics identical to
    the D5 2^3 factor probe."""
    return _d5._mechanism_config(sim, stagger, realloc, partition)


def reserved_gb_factory(partition_cuts, ctu_counts, n_periodic):
    """Factory patch (R157 build_factory): replace ONLY gb_enhanced with the
    mechanism-enabled framework; mcg_no_gb/scg baselines untouched.  Apply
    to simulation_v4.create_mcg_frameworks for static-track runs."""
    return _d5.build_factory(partition_cuts, ctu_counts, n_periodic)


def run_static_cell(scenario: str, distribution: str, sf: int,
                    stagger: bool, realloc: bool, partition: bool,
                    phi: float = 0.75, seed: int = 42) -> dict:
    """Static-track single cell under the periodic mechanism (D5 run_cell).
    Returns gb_enhanced_total + diagnostics.  phi=0.75 identity: all levers
    off must equal R157 baseline (2958 beta / 3053 poisson); stagger+realloc
    must equal R157 SRp (4937 / 5139)."""
    import contextlib
    import io
    from reproduction.core import simulation_v4

    from reproduction.entrypoints import generate_paper_figures_v2 as gp
    _d5.gp = gp
    gp.seed_all(seed)
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public",
    )
    gen = PeriodicMixedFlowGenerator.from_generator(
        sim.flow_generator, phi, stagger=stagger)
    sim.flow_generator = gen
    cuts, ctu_counts, n_periodic = periodic_schedule_config(
        sim, stagger, realloc, partition)
    original_factory = simulation_v4.create_mcg_frameworks
    simulation_v4.create_mcg_frameworks = reserved_gb_factory(
        cuts, ctu_counts, n_periodic)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1, success_metric="bs_decoded",
                paired_framework_randomness=True)
    finally:
        simulation_v4.create_mcg_frameworks = original_factory
    dg = results.get("diagnostics") or {}
    return {
        "gb_total": float(results.get("gb_enhanced_total", 0)),
        "mcg_total": float(results.get("mcg_no_gb_total", 0)),
        "scg_total": float(results.get("scg_total", 0)),
        "diag": {k: v for k, v in dg.items()
                 if isinstance(v, (int, float))},
        "cuts": cuts,
        "ctu_counts": ctu_counts,
        "n_periodic": n_periodic,
    }


def recovery_pct(gb: float, key: str) -> float:
    """D5/D6 unified recovery: (gb - base)/(phi0 - base) * 100."""
    base = R157_GB[key]
    phi0 = R157_GB_PHI0[key]
    return (gb - base) / max(1e-9, phi0 - base) * 100.0


def identity_check(scenario: str = "heavy_beta",
                   sf: int = 300) -> dict:
    """R157 identity verification: levers-off cell must reproduce the R155
    static baseline, SRp must reproduce the R157 mechanism ceiling."""
    res_base = run_static_cell(scenario, "beta" if "beta" in scenario
                               else "poisson", sf,
                               stagger=False, realloc=False,
                               partition=False)
    key = scenario
    gb_base = res_base["gb_total"]
    ok_base = abs(gb_base - R157_GB[key]) < 1e-6
    res_srp = run_static_cell(scenario, "beta" if "beta" in scenario
                              else "poisson", sf,
                              stagger=True, realloc=True, partition=False)
    gb_srp = res_srp["gb_total"]
    ok_srp = abs(gb_srp - R157_SRP_GB[key]) < 1e-6
    return {
        "scenario": scenario,
        "levers_off_gb": gb_base,
        "levers_off_expected": R157_GB[key],
        "levers_off_identity": ok_base,
        "srp_gb": gb_srp,
        "srp_expected": R157_SRP_GB[key],
        "srp_identity": ok_srp,
        "all_pass": ok_base and ok_srp,
    }


# --- agent-track helpers (R158/D6, R159/D7-A), for E4/D9 reuse ---

def build_mixed_sim(scenario: str, distribution: str, num_subframes: int,
                    phi: float = 0.75, stagger: bool = False):
    """Calibration-track sim with the stagger-capable mixed generator
    (R158/D6 build_sim + generator swap)."""
    sim = _d6.build_sim(scenario, distribution, num_subframes)
    gen = PeriodicMixedFlowGenerator.from_generator(
        sim.flow_generator, phi, stagger=stagger)
    sim.flow_generator = gen
    return sim


def build_agent_env(sim, distribution: str, episode_subframes: int,
                    phi: float, stagger: bool, use_features: bool,
                    reward_mode: str, ctu_realloc=None):
    """PeriodEnv (+optional static ctu_realloc; agent track: realloc is
    overwritten by N_CTU actions per R159, kept only for factor checks)."""
    if ctu_realloc is not None:
        return _d7.ReallocPeriodEnv(
            sim.params, sim.channel_model, sim.frame_structure,
            sim.sic_decoder, num_devices=sim.num_devices,
            distribution=distribution, total_subframes=episode_subframes,
            t_sub=sim.t_sub, reward_mode=reward_mode, use_gb=True,
            phi=phi, stagger=stagger, flow_generator=sim.flow_generator,
            use_features=use_features, ctu_realloc=ctu_realloc)
    return _d6.PeriodEnv(
        sim.params, sim.channel_model, sim.frame_structure,
        sim.sic_decoder, num_devices=sim.num_devices,
        distribution=distribution, total_subframes=episode_subframes,
        t_sub=sim.t_sub, reward_mode=reward_mode, use_gb=True,
        phi=phi, stagger=stagger, flow_generator=sim.flow_generator,
        use_features=use_features)


def expected_periodic_on_cg(env, sf: int, cg_id: int) -> float:
    """R158/D6 schedule feature value for a built agent env."""
    return env.expected_periodic_on_cg(sf, cg_id)


def load_agent(path: str, state_dim: int):
    """Load a CMA-PPO checkpoint (agent-track E4/D9 reuse, R158 loader)."""
    return _d6.load_agent(str(path), int(state_dim))


def eval_agent(agent, scenario: str, distribution: str, phi: float,
               stagger: bool, use_features: bool, seed: int = 42,
               num_runs: int = 3, eval_sf: int = 300):
    """Deterministic bs_decoded agent-track eval (R158/D6 eval_agent).

    seed is the first-run seed; run r uses seed + r (matches D6/D7-B
    eval protocol).  eval-only; env rebuilt per run inside the probe."""
    return _d6.eval_agent(agent, scenario, distribution, phi, stagger,
                          use_features, seed, num_runs, eval_sf)


__all__ = [
    "MixedFlowGenerator", "PeriodicMixedFlowGenerator", "PERIOD_TO_TYPE",
    "SLOT_BY_PERIOD", "R157_GB", "R157_GB_PHI0", "R157_SRP_GB",
    "R157_SRP_RECOVERY", "periodic_schedule_config", "reserved_gb_factory",
    "run_static_cell", "recovery_pct", "identity_check",
    "build_mixed_sim", "build_agent_env", "expected_periodic_on_cg",
    "load_agent", "eval_agent",
]