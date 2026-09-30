"""R175: P1b budget-load retrain of the D7-B feature agent (aligned).

Context (R174, docs/design/legacy_5g/TCCN_positive_contribution_standard.md v0.6):
R174 showed legacy-trained agents evaluated under the corrected
budget_constant generator give e2e ~ static SRp +-2% in the aligned
region (learning layer marginal ~= 0) while random phase stays free for
no-feature agents.  The remaining P1b question is whether an agent
RETRAINED under the corrected generator (budget load, aligned class-slot
environment) changes that verdict or improves the aligned-region e2e over
static SRp.  The theoretical ceiling is SRp +- a few percent (random-phase
static is structurally ~20-30% higher), so this probe closes P1b
empirically and provides the first conserved-load checkpoint that any
template B/C retrain matrix would reuse.

Design:
- Train exactly like d6.train_d6 (R161 recipe: 300 ep x 1000 sf,
  reward_mode=paper_e2e_deadline, CMAPPOAgent/PPOConfig, early stop off)
  but with the environment generator = R170 LoadPhaseFlowGenerator
  (load_mode=budget_constant, phase_mode=stagger = aligned class slots,
  phase_seed=seed) instead of the legacy D5MixedFlowGenerator.
- Save to artifacts/legacy_5g/models_budget_p1b/ (NEVER touches production artifacts/legacy_5g/models/):
  cmappo_<scenario>_d6phi<NN>_stg_budget.pt + .metadata.json
  (metadata records load_mode/phase_mode/generator seed).
- Evaluate the new checkpoint (300 sf x 3 runs, seed 42..44) with R174
  eval_cell semantics at: phi=0 (identity vs legacy d7b anchor 4907/5682),
  phi=0.75 {aligned, random}, phi=1.0 {aligned, random}.
- Verdicts compare against static SRp (R173 seeds 42..44) and R174 legacy
  d7b aligned numbers.

Evidence: artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_<scenario>.json.
Read-only w.r.t. production code; new checkpoints only in artifacts/legacy_5g/models_budget_p1b/.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r175"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo  # noqa: E402
from reproduction.core.simulation_v4 import CMAEnvironment  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r174 = _load_tool("perturb_p1b_agent_budget_regate",
                  "perturb_p1b_agent_budget_regate.py")
r170 = _load_tool("perturb_load_phase_control_probe",
                  "perturb_load_phase_control.py")

d6 = r174.d6
LoadPhaseFlowGenerator = r170.LoadPhaseFlowGenerator
STATE_DIM_D6 = d6.STATE_DIM_D6
MAIN = "aos_cqf"
SEED = 42
NUM_RUNS = 3
EVAL_SF = 300
DEFAULT_MODELS_DIR = "artifacts/legacy_5g/models_budget_p1b"
DIST_BY_SCENARIO = {"heavy_beta": "beta", "heavy_poisson": "poisson"}
TRAIN_PHI = 0.75


def model_path(scenario: str, phi: float, models_dir: str) -> Path:
    tag = (f"{scenario}_d6phi{int(round(phi * 100))}_stg_budget")
    return Path(models_dir) / f"cmappo_{tag}.pt"


def build_train_env(sim, distribution: str, train_sf: int, phi: float,
                    seed: int):
    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode="stagger", phase_seed=seed)
    return d6.PeriodEnv(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices, distribution=distribution,
        total_subframes=train_sf, t_sub=sim.t_sub,
        reward_mode="paper_e2e_deadline", use_gb=True,
        phi=phi, stagger=True, flow_generator=gen, use_features=True)


def train_budget(scenario: str, distribution: str, episodes: int,
                 train_sf: int, phi: float, seed: int, early_stop: int,
                 eval_window: int, models_dir: str):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sim = d6.build_sim(scenario, distribution, train_sf)
    env = build_train_env(sim, distribution, train_sf, phi, seed)
    config = PPOConfig()
    config.state_dim = STATE_DIM_D6
    agent = CMAPPOAgent(config)
    t0 = time.time()
    rewards = train_cmappo(agent, env, num_episodes=episodes, verbose=True,
                           update_interval=50,
                           early_stop_patience=early_stop,
                           eval_window=eval_window)
    wall = time.time() - t0
    tag = f"{scenario}_d6phi{int(round(phi * 100))}_stg_budget"
    os.makedirs(models_dir, exist_ok=True)
    save_path = str(Path(models_dir) / f"cmappo_{tag}.pt")
    agent.save(save_path)
    metadata = {
        "schema_version": 1,
        "model_path": save_path,
        "distribution": distribution,
        "scenario": scenario,
        "config_track": "calibration",
        "purpose": "P1b budget-load D7-B aligned retrain (R175)",
        "phi": phi,
        "load_mode": "budget_constant",
        "phase_mode": "stagger",
        "stagger": True,
        "state_dim": STATE_DIM_D6,
        "feature_dim": d6.FEATURE_DIM,
        "training_episodes": episodes,
        "subframes": train_sf,
        "reward_mode": "paper_e2e_deadline",
        "action_projection_mode": "paper_dynamic_repetition",
        "seed": seed,
        "early_stop_patience": early_stop,
        "eval_window": eval_window,
        "wall_s": round(wall, 1),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    Path(save_path + ".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    return tag, save_path, rewards, wall


def _mean(vals):
    return float(sum(vals)) / len(vals) if vals else float("nan")


def eval_checkpoint(agent, scenario: str, distribution: str, runs: int,
                    sf: int) -> dict:
    """R174-style eval cells: phi0 anchor, phi0.75 & phi1 aligned/random."""
    cells = [
        ("phi0_anchor", 0.0, "stagger"),
        ("phi0.75_aligned", 0.75, "stagger"),
        ("phi0.75_random", 0.75, "random_per_device"),
        ("phi1_aligned", 1.0, "stagger"),
        ("phi1_random", 1.0, "random_per_device"),
    ]
    out = {}
    for col, phi, phase_mode in cells:
        runs_out = r174.eval_cell(agent, scenario, distribution, phi,
                                  phase_mode, True, True, SEED, runs, sf)
        out[col] = {
            "phi": phi,
            "phase_mode": phase_mode,
            "gb_5g_mean": _mean([r["gb_total_5g"] for r in runs_out]),
            "gb_5g_runs": [r["gb_total_5g"] for r in runs_out],
            "e2e_aos_mean": _mean([r["e2e_success"][MAIN]
                                   for r in runs_out]),
            "e2e_aos_runs": [r["e2e_success"][MAIN] for r in runs_out],
        }
        print("  %-16s gb=%6.0f e2e=%6.0f" % (
            col, out[col]["gb_5g_mean"], out[col]["e2e_aos_mean"]),
            flush=True)
    return out


def _r174_legacy(scenario: str) -> dict:
    """R174 legacy d7b aligned means (same runs/seeds) for comparison."""
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_p1b_agent_budget_regate.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d['results'].get(scenario, {})
    out = {}
    for phi in (0.75, 1.0):
        col = f"d7b@{phi:g}|stagger"
        row = rows.get(col)
        if row:
            out[phi] = {"gb": row["gb_5g_mean"], "e2e": row["e2e_aos_mean"]}
    return out


def _r173_static(scenario: str) -> dict:
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for c in d.get("cells", []):
        if c["scenario"] != scenario or int(c["seed"]) not in (42, 43, 44):
            continue
        key = (float(c["phi"]), c["col"])
        out.setdefault(key, []).append({
            "gb": float(c["gb_total_5g"]),
            "e2e": float(c["e2e_success"][MAIN]),
        })
    agg = {}
    for (phi, col), rows in out.items():
        agg.setdefault(phi, {})[col] = {
            "gb": _mean([r["gb"] for r in rows]),
            "e2e": _mean([r["e2e"] for r in rows]),
        }
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", default="heavy_beta",
                    choices=list(DIST_BY_SCENARIO))
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--train-sf", type=int, default=1000)
    ap.add_argument("--eval-runs", type=int, default=NUM_RUNS)
    ap.add_argument("--eval-sf", type=int, default=EVAL_SF)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--early-stop", type=int, default=0)
    ap.add_argument("--eval-window", type=int, default=50)
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ap.add_argument("--skip-train", action="store_true",
                    help="eval-only from an existing budget checkpoint")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    scenario = args.scenario
    distribution = DIST_BY_SCENARIO[scenario]
    episodes = 2 if args.smoke else args.episodes
    train_sf = 40 if args.smoke else args.train_sf
    eval_runs = 1 if args.smoke else args.eval_runs
    eval_sf = 40 if args.smoke else args.eval_sf
    t_all = time.time()

    if not args.skip_train:
        print(f"=== R175 train {scenario} phi={TRAIN_PHI:g} aligned "
              f"(budget) ep={episodes} sf={train_sf} seed={args.seed} ===",
              flush=True)
        tag, save_path, rewards, wall = train_budget(
            scenario, distribution, episodes, train_sf, TRAIN_PHI,
            args.seed, args.early_stop, args.eval_window, args.models_dir)
        print(f"trained {tag} wall={wall:.0f}s -> {save_path}", flush=True)
    else:
        save_path = model_path(scenario, TRAIN_PHI, args.models_dir)
        if not save_path.exists():
            print(f"missing checkpoint: {save_path}", flush=True)
            return 2

    agent = d6.load_agent(str(save_path), STATE_DIM_D6)
    print(f"=== R175 eval {scenario} (sf={eval_sf} runs={eval_runs}) ===",
          flush=True)
    ev = eval_checkpoint(agent, scenario, distribution, eval_runs, eval_sf)

    verdicts = {}
    if eval_sf == EVAL_SF and eval_runs == NUM_RUNS:
        legacy = _r174_legacy(scenario)
        stat = _r173_static(scenario)
        verdicts = {"adjudicated": True}
        rows = {}
        for phi_key, col_al, col_rd in (
                ("0.75", "phi0.75_aligned", "phi0.75_random"),
                ("1.0", "phi1_aligned", "phi1_random")):
            al = ev[col_al]
            rd = ev[col_rd]
            phi = float(phi_key)
            srp = stat.get(phi, {}).get("srp", {})
            lg = legacy.get(phi, {})
            rows[phi_key] = {
                "retrained_aligned_e2e": al["e2e_aos_mean"],
                "retrained_aligned_gb": al["gb_5g_mean"],
                "retrained_random_e2e": rd["e2e_aos_mean"],
                "legacy_d7b_aligned_e2e": lg.get("e2e"),
                "legacy_d7b_aligned_gb": lg.get("gb"),
                "static_srp_e2e": srp.get("e2e"),
                "retrained_minus_srp_e2e": (
                    al["e2e_aos_mean"] - srp["e2e"]
                    if srp.get("e2e") is not None else None),
                "retrained_minus_legacy_e2e": (
                    al["e2e_aos_mean"] - lg["e2e"]
                    if lg.get("e2e") is not None else None),
                "retrained_gt_srp_e2e": bool(
                    srp.get("e2e") is not None
                    and al["e2e_aos_mean"] > srp["e2e"]),
                "retrained_gt_legacy_e2e": bool(
                    lg.get("e2e") is not None
                    and al["e2e_aos_mean"] > lg["e2e"]),
            }
            print(f"  phi={phi_key}: retrained aligned e2e "
                  f"{al['e2e_aos_mean']:.0f} | legacy d7b "
                  f"{lg.get('e2e')} | SRp {srp.get('e2e')} | "
                  f"rnd {rd['e2e_aos_mean']:.0f}", flush=True)
        phi0 = ev.get("phi0_anchor", {})
        verdicts["rows"] = rows
        verdicts["phi0_anchor_e2e"] = (phi0.get("e2e_aos_mean")
                                       if phi0 else None)
        verdicts["phi0_anchor_gb"] = phi0.get("gb_5g_mean") if phi0 else None

    out = {
        "protocol": {
            "probe": "R175 P1b budget-load D7-B aligned retrain",
            "scenario": scenario, "distribution": distribution,
            "train_phi": TRAIN_PHI, "train_episodes": episodes,
            "train_sf": train_sf, "seed": args.seed,
            "generator": "budget_constant (R170) phase=stagger",
            "eval_sf": eval_sf, "eval_runs": eval_runs,
            "model_path": str(save_path),
        },
        "eval": ev,
        "verdicts": verdicts,
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / f"perturb_p1b_retrain_budget_{scenario}.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"R175 total wall {time.time() - t_all:.0f}s -> {out_path}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())