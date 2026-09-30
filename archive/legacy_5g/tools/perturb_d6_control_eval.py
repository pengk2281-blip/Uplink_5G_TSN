"""D6 control eval (R158 evidence gap closure, local machine).

Production R136 event-trained agent (20-dim obs, no periodic feature)
evaluated on the SAME mixed phi=0.75 traffic/seed as the D6 feature-agent.
Expected control recovery ~0-10% (R156 attribution level); if control
recovers substantially, D6 gains are not cleanly attributable to the
structure-aware retraining.

Pre-registered acceptance (written before running):
  - "control clean": ctrl_recovery_pct < 10 on both heavy scenarios
    (i.e. production agent does NOT spontaneously adapt to periodic
    structure) => D6 agent gains can be attributed to feature + retrain.
  - "control contaminated": >= 10 => investigate before trusting D6.

Outputs: artifacts/legacy_5g/logs/perturb_D6_control.json.  Read-only probe.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

_d6_path = tool_path("perturb_d6_mixed_retrain.py")
_spec = importlib.util.spec_from_file_location("perturb_d6", _d6_path)
d6 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(d6)

BASE_OBS_DIM = d6.BASE_OBS_DIM
EVAL_SF = d6.EVAL_SUBFRAMES
SEED = d6.SEED
PHI = 0.75
R155_GB = d6.R155_GB
MODELS_DIR = ROOT / "artifacts/legacy_5g/models"


def eval_control(scenario: str, distribution: str, stagger: bool = False,
                 num_runs: int = 3) -> dict:
    key = f"{scenario}_{distribution}"
    ctrl_path = MODELS_DIR / f"cmappo_{scenario}_{distribution}.pt"
    assert ctrl_path.exists(), f"missing production model: {ctrl_path}"
    ctrl = d6.load_agent(str(ctrl_path), BASE_OBS_DIM)
    totals = d6.eval_agent(ctrl, scenario, distribution, PHI, stagger,
                           use_features=False, seed=SEED,
                           num_runs=num_runs, eval_sf=EVAL_SF)
    mean = float(np.mean(totals))
    phi0 = R155_GB[key]["phi0"]
    base = R155_GB[key]["base"]
    rec = (mean - base) / (phi0 - base) * 100.0
    return {"ctrl_gb_mean": mean, "ctrl_gb_runs": totals,
            "ctrl_recovery_pct": rec, "gb_phi0": phi0, "gb_base": base}


def main() -> int:
    out = {"protocol": {"phi": PHI, "stagger": False, "seed": SEED,
                        "eval_sf": EVAL_SF, "eval_runs": 3,
                        "obs_dim": BASE_OBS_DIM, "feature": False,
                        "model_source": "R136 production (calibration)"},
           "cells": {}}
    verdicts = {}
    for scenario, distribution in (("heavy", "beta"), ("heavy", "poisson")):
        key = f"{scenario}_{distribution}"
        try:
            cell = eval_control(scenario, distribution)
        except AssertionError as exc:
            print(f"[warn] {key}: {exc}")
            out["cells"][key] = {"error": str(exc)}
            continue
        out["cells"][key] = cell
        rec = cell["ctrl_recovery_pct"]
        verdicts[key] = "control-clean" if rec < 10 else "control-contaminated"
        print(f"{key}: ctrl_gb={cell['ctrl_gb_mean']:.0f} "
              f"recovery={rec:+.1f}%  runs={cell['ctrl_gb_runs']}  "
              f"[{verdicts[key]}]", flush=True)
    out["verdicts"] = verdicts
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_D6_control.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())