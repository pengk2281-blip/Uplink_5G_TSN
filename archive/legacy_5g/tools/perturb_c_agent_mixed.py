"""R156 probe: agent-on-mixed — does CMA-PPO adapt to mixed traffic?

Attribution follow-up to R155 (perturbation C). R155 measured the
mixed-traffic mismatch on the STATIC track (no agent). This probe
re-runs the same cells on the AGENT track (production CMA-PPO models)
to separate two hypotheses:

  H1 (policy mismatch): the trained policy ALSO degrades on mixed
      traffic ~ like static -> the failure is generic to the MCG
      mechanism / GB capacity; repair requires retraining on mixed
      traffic or a periodic-aware policy (C's repair story = TRAINING).
  H2 (policy adaptation): the agent's dynamic {N_CTU, N_r, N_GB}
      reconfiguration absorbs part of the slot-0 concentration
      (e.g. shifting CTU budgets across CGs) -> agent >> static on
      mixed cells; repair story = the paper's CMA-PPO already helps,
      and the remaining gap is GB rescue-capacity saturation (C's
      repair story = MECHANISM, e.g. dynamic N_GB scaling).

Pre-registered expectations (written BEFORE running):

MECHANISM: The agent observes per-CG collision/singleton/idle counts
  each subframe. Slot-0 concentration inflates the collision count of
  CG1 (slot 0 belongs to CG2 per Fig.3 Case 2... in any case ONE CG's
  collision counter). A policy trained on event traffic has seen high
  collision counts (heavy scenarios are collision-dominated), so it
  should react by reconfiguring — but its reactions were learned for
  APERIODIC bursts, not a persistent periodic pattern.

EXPECTED CURVE SHAPE:
  - agent-on-mixed sits BETWEEN static-on-mixed and production-agent-
    on-pure-event: partial adaptation;
  - the adaptation gap (agent - static, on mixed cells) should be
    LARGER at mid phi (0.25-0.5, concentration visible but recoverable)
    than at phi=0.75 (rescue capacity saturated regardless of policy).

ADOPTION/ATTRIBUTION THRESHOLDS (pre-registered):
  Let d_static(phi) = static mixed drop vs static pure (R155 values),
      d_agent(phi)  = agent mixed drop vs agent pure (this probe).
  - H1 confirmed (training story) if d_agent >= 0.8 * d_static at
    phi=0.5 (agent degrades almost as much);
  - H2 confirmed (mechanism story) if d_agent <= 0.4 * d_static at
    phi=0.5 (agent absorbs most of the drop);
  - in between: mixed attribution — report both.

RNG/CONFIRMATION: seed_all(42) per cell; production models from
  artifacts/legacy_5g/models/ (R136 deterministic retrain); phi=0 agent cells must
  reproduce the production agent-track baselines (same seed, same
  harness); paired by construction against R155 static cells (same
  seed, same flow generator class).

Cells: heavy_beta + heavy_poisson (the two mismatch-confirmed
  scenarios) x phi {0, 0.25, 0.5, 0.75} x agent track, 300sf,
  bs_decoded. Static numbers come from R155 (same seeds/cells).

Outputs: artifacts/legacy_5g/logs/perturb_C_agent_mixed.json + printed attribution table.
Read-only probe; production untouched.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction import fig67  # noqa: E402
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig  # noqa: E402
from perturb_c_mixed import build_mixed_sim  # noqa: E402

PHI_GRID = [0.0, 0.25, 0.50, 0.75]
SCENARIOS = [("heavy", "beta"), ("heavy", "poisson")]
NUM_SUBFRAMES = 300
SEED = 42

# R155 static-track drops (vs phi=0), pre-extracted for the printed
# attribution table; source: artifacts/legacy_5g/logs/perturb_C_mixed.json
R155_STATIC_GB = {
    "heavy_beta": {0.0: 5409, 0.25: 5266, 0.5: 4368, 0.75: 2958},
    "heavy_poisson": {0.0: 7231, 0.25: 6191, 0.5: 4897, 0.75: 3053},
}


def run_agent_cell(scenario: str, distribution: str, phi: float) -> dict:
    gp.seed_all(SEED)
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario),
        NUM_SUBFRAMES, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario),
        "paper_public",
    )
    if phi > 0:
        build_mixed_sim(sim, phi)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    agent = CMAPPOAgent(PPOConfig())
    model_path = fig67._agent_model_path(scenario, distribution, "artifacts/legacy_5g/models")
    agent.load(model_path)
    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison_with_agent(
            agent, num_runs=1, success_metric="bs_decoded")
    dg = results.get("diagnostics") or {}
    # Agent-track result fields are gb_total/mcg_total/scg_total
    # (unlike the static track's gb_enhanced_total/mcg_no_gb_total).
    return {
        "gb_total": float(results.get("gb_total", 0) or 0),
        "mcg_total": float(results.get("mcg_total", 0) or 0),
        "diag": {k: v for k, v in dg.items()
                 if isinstance(v, (int, float))},
    }


def main() -> int:
    out = {}
    print("scenario        phi   agent_gb  agent_mcg   d_agent   d_static   ratio  verdict")
    for scenario, distribution in SCENARIOS:
        key = f"{scenario}_{distribution}"
        out[key] = {}
        base = None
        d_static_base = None
        for phi in PHI_GRID:
            cell = run_agent_cell(scenario, distribution, phi)
            out[key][str(phi)] = cell
            if base is None:
                base = cell["gb_total"]
                d_static_base = R155_STATIC_GB[key][0.0]
            d_agent = 100 * (cell["gb_total"] - base) / base
            d_static = 100 * (R155_STATIC_GB[key][phi] - d_static_base) / d_static_base
            ratio = (d_agent / d_static) if abs(d_static) > 1e-9 else float("nan")
            verdict = ("H1-training" if (phi == 0.5 and ratio >= 0.8) else
                       "H2-mechanism" if (phi == 0.5 and ratio <= 0.4) else "")
            print(f"{key:14s} {phi:4.2f} {cell['gb_total']:9.0f} "
                  f"{cell['mcg_total']:10.0f} {d_agent:+8.1f}% {d_static:+9.1f}% "
                  f"{ratio:6.2f}  {verdict}", flush=True)
        print(flush=True)
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_C_agent_mixed.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"evidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
