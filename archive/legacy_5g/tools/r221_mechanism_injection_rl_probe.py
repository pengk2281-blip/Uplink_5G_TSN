"""R221: mechanism-injected RL probe (pre-registered, small budget).

Question (from the thesis-proposal narrative decision): can the known
mechanism insight -- the gateway freshness-death family (R188/R189: 5G-decoded
but end-to-end failed flows are the dominant recoverable loss) -- be injected
into the CMA-PPO reward so the *learned* controller improves e2e success?
If yes, a "mechanism-informed RL" narrative becomes viable; if no, the
deterministic two-layer mechanism narrative stands and RL stays a baseline.

Injection form (minimal, pre-registered):
    reward' = N_suc - lam * (N_dec - N_suc)
where N_suc = paper Eq.(17) e2e success count (paper_e2e_deadline mode),
N_dec = BS decoded count (_successful_transmission_count).  The bracket is
exactly the "decoded but not delivered e2e" waste family.  lam in {0.5, 1.0}.

Arms: A0 = no injection (fresh baseline, same budget recipe),
      A1 = lam 0.5, A2 = lam 1.0.

Training: R175-budget recipe halved (episodes=150, train_sf=500, phi=0.75,
stagger, budget_constant, seed=42).  A0 is retrained under the identical
recipe (no reuse of the R175 checkpoints) so all arms are paired.
Eval: r174.eval_cell driver, cells phi0_anchor / phi0.75_aligned /
phi1_aligned, runs=5 (seed 42+run), eval_sf=300, deterministic policy.

PRE-REGISTERED VERDICTS (frozen before any run; recorded in the log):
  V0 (training health): for every arm, mean of last-50 episode rewards >
      mean of first-50 (rising gate; scale-invariant per arm).
  V1 (no-harm): on phi0.75_aligned e2e, paired diff (arm - A0) 95% CI
      (t=2.776, df=4) lower bound >= -1% of the A0 mean, for A1 and A2.
  V2 (gain): at least one injection arm's paired diff CI lies entirely > 0
      on phi0.75_aligned e2e.
  V3 (decision): mechanism-injection narrative justified iff V0 & V1 & V2;
      otherwise register an honest negative and keep RL as baseline only.

Outputs: artifacts/legacy_5g/logs/r221_mechanism_injection_rl_probe.json (full) /
_smoke.json (--smoke).  Checkpoints in artifacts/legacy_5g/models_budget_p1b/r221/ (gitignored).
Read-only w.r.t. production code and production artifacts/legacy_5g/models/.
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
import math
import os
import random
import sys
import time
import types
from datetime import datetime
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r221"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo  # noqa: E402
from reproduction.core.simulation_v4 import _successful_transmission_count  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r175 = _load_tool("perturb_p1b_retrain_budget", "perturb_p1b_retrain_budget.py")
r174 = r175.r174
d6 = r175.d6

MAIN = "aos_cqf"
SEED = 42
SCENARIO = "heavy_beta"
DISTRIBUTION = "beta"
TRAIN_PHI = 0.75
T_CRIT = 2.776  # t_{0.975, df=4} for runs=5

ARMS = [
    {"id": "A0", "lam": 0.0, "desc": "no injection (fresh baseline)"},
    {"id": "A1", "lam": 0.5, "desc": "freshness-waste shaping lam=0.5"},
    {"id": "A2", "lam": 1.0, "desc": "freshness-waste shaping lam=1.0"},
]

PREREG = {
    "frozen_at": "2026-09-17 (before any training run of this probe)",
    "injection_form": "reward' = N_suc - lam * (N_dec - N_suc); "
                      "N_suc = paper_e2e_deadline Eq.(17) count, "
                      "N_dec = _successful_transmission_count(results_5g)",
    "arms": [a["id"] + " lam=" + str(a["lam"]) for a in ARMS],
    "train": {"episodes_full": 150, "train_sf_full": 500, "phi": TRAIN_PHI,
              "phase_mode": "stagger", "load_mode": "budget_constant",
              "seed": SEED,
              "note": "R175 budget recipe halved; A0 retrained fresh"},
    "eval": {"cells": ["phi0_anchor", "phi0.75_aligned", "phi1_aligned"],
             "runs": 5, "eval_sf": 300, "policy": "deterministic"},
    "verdicts": {
        "V0": "rising gate: mean(last50 ep rewards) > mean(first50) per arm",
        "V1": "no-harm: paired diff CI lower bound >= -1% of A0 mean "
              "on phi0.75_aligned e2e, for A1 and A2",
        "V2": "gain: >=1 injection arm paired diff CI entirely > 0 "
              "on phi0.75_aligned e2e",
        "V3": "decision: injection narrative justified iff V0&V1&V2; "
              "else honest negative, RL stays baseline",
    },
}

EVAL_CELLS = [
    ("phi0_anchor", 0.0, "stagger"),
    ("phi0.75_aligned", 0.75, "stagger"),
    ("phi1_aligned", 1.0, "stagger"),
]


def _install_shaping(env, lam: float, counter: dict):
    """Wrap env._reward_from_results: r' = r - lam * max(0, N_dec - r)."""
    orig = env._reward_from_results

    def _shaped(self, flows, results_5g, stats_5g=None,
                _orig=orig, _lam=lam, _ctr=counter):
        raw = _orig(flows, results_5g, stats_5g)
        decoded = float(_successful_transmission_count(results_5g))
        _ctr["calls"] += 1
        _ctr["waste_sum"] += max(0.0, decoded - raw)
        return raw - _lam * max(0.0, decoded - raw)

    env._reward_from_results = types.MethodType(_shaped, env)


def train_arm(arm: dict, episodes: int, train_sf: int, models_dir: Path):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    sim = d6.build_sim(SCENARIO, DISTRIBUTION, train_sf)
    env = r175.build_train_env(sim, DISTRIBUTION, train_sf, TRAIN_PHI, SEED)
    counter = {"calls": 0, "waste_sum": 0.0}
    if arm["lam"] > 0.0:
        _install_shaping(env, arm["lam"], counter)
    config = PPOConfig()
    config.state_dim = r175.STATE_DIM_D6
    agent = CMAPPOAgent(config)
    t0 = time.time()
    rewards = train_cmappo(agent, env, num_episodes=episodes, verbose=False,
                           update_interval=50, early_stop_patience=0,
                           eval_window=50)
    wall = time.time() - t0
    models_dir.mkdir(parents=True, exist_ok=True)
    save_path = str(models_dir / f"cmappo_r221_{SCENARIO}_{arm['id']}.pt")
    agent.save(save_path)
    meta = {
        "schema_version": 1,
        "model_path": save_path,
        "probe": "R221 mechanism-injection",
        "arm": arm["id"], "lam": arm["lam"],
        "scenario": SCENARIO, "distribution": DISTRIBUTION,
        "training_episodes": episodes, "subframes": train_sf,
        "reward_mode": "paper_e2e_deadline + freshness-waste shaping",
        "seed": SEED, "wall_s": round(wall, 1),
        "shaping_calls": counter["calls"],
        "shaping_waste_sum": round(counter["waste_sum"], 1),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    Path(save_path + ".metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    return agent, rewards, wall, counter


def load_arm(arm: dict, models_dir: Path):
    config = PPOConfig()
    config.state_dim = r175.STATE_DIM_D6
    agent = CMAPPOAgent(config)
    agent.load(str(models_dir / f"cmappo_r221_{SCENARIO}_{arm['id']}.pt"))
    return agent


def eval_arm(agent, runs: int, eval_sf: int, cells) -> dict:
    out = {}
    for col, phi, phase_mode in cells:
        runs_out = r174.eval_cell(agent, SCENARIO, DISTRIBUTION, phi,
                                  phase_mode, True, True, SEED, runs, eval_sf)
        out[col] = {
            "e2e_runs": [r["e2e_success"][MAIN] for r in runs_out],
            "gb_runs": [r["gb_total_5g"] for r in runs_out],
        }
        out[col]["e2e_mean"] = float(np.mean(out[col]["e2e_runs"]))
        out[col]["gb_mean"] = float(np.mean(out[col]["gb_runs"]))
        print("  %-16s e2e=%8.1f gb=%8.1f" % (
            col, out[col]["e2e_mean"], out[col]["gb_mean"]), flush=True)
    return out


def _paired_ci(a: list, b: list):
    """paired diff a-b over runs: mean, halfwidth (t=2.776, df=4)."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    m = float(np.mean(diffs))
    if n < 2:
        return m, 0.0
    sd = float(np.std(diffs, ddof=1))
    return m, T_CRIT * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        episodes, train_sf, runs, eval_sf = 15, 100, 1, 60
        cells = [EVAL_CELLS[1]]
        log_path = ROOT / "artifacts/legacy_5g/logs" / "r221_mechanism_injection_rl_probe_smoke.json"
    else:
        episodes, train_sf, runs, eval_sf = 150, 500, 5, 300
        cells = EVAL_CELLS
        log_path = ROOT / "artifacts/legacy_5g/logs" / "r221_mechanism_injection_rl_probe.json"

    models_dir = Path("artifacts/legacy_5g/models_budget_p1b") / "r221"
    log = {"probe": "R221 mechanism-injection RL",
           "pre_registered": PREREG, "mode": "smoke" if args.smoke else "full",
           "scenario": SCENARIO, "arms": {}, "started_at":
           datetime.now().isoformat(timespec="seconds")}

    t_all = time.time()
    for arm in ARMS:
        print("[R221] arm %s (lam=%.2f)" % (arm["id"], arm["lam"]), flush=True)
        ckpt = models_dir / f"cmappo_r221_{SCENARIO}_{arm['id']}.pt"
        if args.skip_train and ckpt.exists():
            agent = load_arm(arm, models_dir)
            rewards, wall, counter = [], None, {"calls": -1, "waste_sum": -1}
            print("  loaded checkpoint %s" % ckpt, flush=True)
        else:
            agent, rewards, wall, counter = train_arm(
                arm, episodes, train_sf, models_dir)
            print("  trained %d ep wall=%.0fs shaping_calls=%d" % (
                episodes, wall, counter["calls"]), flush=True)
        ev = eval_arm(agent, runs, eval_sf, cells)
        entry = {"lam": arm["lam"], "desc": arm["desc"], "eval": ev,
                 "train_wall_s": wall, "shaping": counter}
        if rewards:
            r50_first = float(np.mean(rewards[:50]))
            r50_last = float(np.mean(rewards[-50:]))
            entry["reward_first50"] = r50_first
            entry["reward_last50"] = r50_last
            entry["V0_rising"] = bool(r50_last > r50_first)
        log["arms"][arm["id"]] = entry

    verdicts = {}
    if not args.smoke:
        a0 = log["arms"]["A0"]["eval"]["phi0.75_aligned"]
        base = a0["e2e_mean"]
        v1 = True
        v2 = False
        diffs = {}
        for aid in ("A1", "A2"):
            arm_e2e = log["arms"][aid]["eval"]["phi0.75_aligned"]["e2e_runs"]
            m, hw = _paired_ci(arm_e2e, a0["e2e_runs"])
            diffs[aid] = {"mean": round(m, 2), "hw": round(hw, 2),
                          "lo": round(m - hw, 2), "hi": round(m + hw, 2)}
            if m - hw < -0.01 * base:
                v1 = False
            if m - hw > 0:
                v2 = True
        v0 = all(log["arms"][a["id"]].get("V0_rising", False) for a in ARMS)
        verdicts = {
            "V0_rising_all": v0,
            "V1_no_harm": v1,
            "V2_gain": v2,
            "V3_injection_justified": bool(v0 and v1 and v2),
            "paired_diffs_phi075_aligned": diffs,
            "a0_phi075_aligned_mean": base,
        }
    log["verdicts"] = verdicts
    log["wall_total_s"] = round(time.time() - t_all, 1)
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print("[R221] verdicts: %s" % json.dumps(verdicts), flush=True)
    print("[R221] log -> %s" % log_path, flush=True)


if __name__ == "__main__":
    main()
