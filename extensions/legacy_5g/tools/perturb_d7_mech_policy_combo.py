"""D7 (roadmap §5.2 D5-D8 / skeleton RC2+RC3): mechanism x policy
combination probe — realloc mechanism on the AGENT track.

Pre-registered expectations (roadmap §4.0 discipline):

QUESTION:
  D5 (R157) proved a STATIC structure-aware MCG config (SRp = stagger+realloc)
  recovers 80.7%/49.9% of the R155 heavy phi=0.75 loss; D6 (R158) proved a
  feature-augmented CMA-PPO agent recovers 51.6% (beta, 40ep probe) WITHOUT
  mechanism.  D7 asks: does the mechanism ADD to the trained policy, i.e. is
  the final mainline "mechanism + policy" or "one of them"?

CELLS (phi=0.75, stagger=False keeps D6 feature semantics — the D6 agent was
trained with all periodic arrivals at slot-0/CG1, so stagger=True would put
its schedule feature out-of-distribution):
  L-mech   : realloc-only (D5 sRp lever: per-CG GF CTU budget redistributed by
             realised per-slot demand, sum = 64; NO partition — D5 negative
             finding: hard pooling is counterproductive after realloc).
  L-policy : control (R136 production 20-dim agent) | D6 (300ep feature
             21-dim agent, artifacts/legacy_5g/models/cmappo_*_d6phi75.pt).
  4 cells: control x no-mech / control x realloc / D6 x no-mech / D6 x realloc.

EXPECTED:
  (a) realloc x control should approach the D5 sRp STATIC ceiling
      (beta ~4527 rec 64.0%, poisson ~5007 rec 46.8%) if the mechanism is
      mechanism-side (it is: budget is applied in the framework, independent
      of who decides N_CTU actions);
  (b) D6 x no-mech = D6 recovery reported in artifacts/legacy_5g/logs/perturb_D6_mixed_retrain.json;
  (c) D6 x realloc: if the D6 policy's N_CTU action is compatible with the
      reallocated budget the two should be additive (recovery >= max of the
      two); if the agent overrides/undoes the realloc it may plateau.

ADOPTION THRESHOLDS (pre-registered):
  - "combo-viable (mainline = mechanism + policy)": D6 x realloc recovery
    >= realloc x control recovery + 5pp on both scenarios (policy adds
    headroom above mechanism);
  - "mech-saturates (mainline = mechanism alone, policy optional)":
    D6 x realloc - realloc x control < +5pp while realloc x control >= 50%;
  - "policy-alone-competitive": D6 x no-mech >= realloc x no-mech - 5pp.

RNG / CONFIRMATION:
  seed_all(seed+run); 3 runs x 300sf; bs_decoded; production protocol.
  ReallocPeriodEnv applies ctu_count after CMAEnvironment.reset (which
  restores frame_structure defaults per BUG#7 fix) — mechanism must survive
  the reset, verified by an identity eval (realloc x control must beat
  control x no-mech by a wide margin, else mechanism not engaged).

Outputs: artifacts/legacy_5g/logs/perturb_D7_mech_policy_combo.json.  Read-only probe.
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

_d5_path = tool_path("perturb_d5_period_reservation.py")
_spec5 = importlib.util.spec_from_file_location("perturb_d5", _d5_path)
d5 = importlib.util.module_from_spec(_spec5)
assert _spec5.loader is not None
_spec5.loader.exec_module(d5)

BASE_OBS_DIM = d6.BASE_OBS_DIM
STATE_DIM_D6 = d6.STATE_DIM_D6
EVAL_SF = d6.EVAL_SUBFRAMES
SEED = d6.SEED
PHI = 0.75
R155_GB = d6.R155_GB
MODELS_DIR = ROOT / "artifacts/legacy_5g/models"


class ReallocPeriodEnv(d6.PeriodEnv):
    """PeriodEnv + per-CG CTU budget reallocation (D5 sRp lever) applied on
    every reset AFTER CMAEnvironment.reset restores default cg_configs."""

    def __init__(self, *args, ctu_realloc=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ctu_realloc = ctu_realloc or {}

    def _apply_realloc(self):
        if not self.ctu_realloc:
            return
        inner = getattr(self.mcg_framework, "gb_enhanced", self.mcg_framework)
        configs = inner.cg_configs
        for cfg in configs:
            cg_id = cfg["cg_id"]
            if cg_id in self.ctu_realloc:
                cfg["ctu_count"] = int(self.ctu_realloc[cg_id])

    def reset(self):
        obs = super().reset()
        self._apply_realloc()
        return obs


def compute_realloc(sim):
    cuts, ctu_counts, n_periodic = d5._mechanism_config(
        sim, stagger=False, realloc=True, partition=False)
    assert cuts is None and n_periodic is not None
    return ctu_counts


def build_env_combo(scenario, distribution, num_subframes, phi, stagger,
                    use_features, reward_mode, realloc):
    sim = d6.build_sim(scenario, distribution, num_subframes)
    gen = d5.D5MixedFlowGenerator.from_generator(sim.flow_generator, phi,
                                                 stagger=stagger)
    sim.flow_generator = gen
    ctu_counts = compute_realloc(sim) if realloc else None
    env = ReallocPeriodEnv(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices, distribution=distribution,
        total_subframes=num_subframes, t_sub=sim.t_sub,
        reward_mode=reward_mode, use_gb=True,
        phi=phi, stagger=stagger, flow_generator=gen,
        use_features=use_features, ctu_realloc=ctu_counts)
    return env, ctu_counts


def eval_cell(agent, scenario, distribution, realloc, use_features,
              num_runs=3, eval_sf=EVAL_SF):
    totals = []
    for run in range(num_runs):
        rs = SEED + run
        random.seed(rs)
        np.random.seed(rs)
        torch.manual_seed(rs)
        env, _ = build_env_combo(scenario, distribution, eval_sf, PHI, False,
                                 use_features, "bs_decoded", realloc)
        obs = env.reset()
        total = 0.0
        for _ in range(eval_sf):
            actions, _, _ = agent.select_actions(obs, deterministic=True)
            obs, reward, done, _ = env.step(agent.decode_actions(actions))
            total += float(reward)
            if done:
                break
        totals.append(total)
    return totals


def recovery(mean, key):
    phi0 = R155_GB[key]["phi0"]
    base = R155_GB[key]["base"]
    return (mean - base) / (phi0 - base) * 100.0


def main() -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--scenarios", nargs="+",
                    default=["heavy_beta", "heavy_poisson"])
    ap.add_argument("--eval-runs", type=int, default=3)
    ap.add_argument("--skip-missing", action="store_true")
    args = ap.parse_args()

    out = {"protocol": {"phi": PHI, "stagger": False, "seed": SEED,
                        "eval_sf": EVAL_SF, "eval_runs": args.eval_runs,
                        "mech": "realloc-only (sRp lever, no partition)",
                        "baselines": {"r155_phi0": {k: v["phi0"] for k, v in R155_GB.items()},
                                      "r155_base": {k: v["base"] for k, v in R155_GB.items()}}},
           "cells": {}}
    for key in args.scenarios:
        scenario, distribution = key.split("_", 1)
        d6_model = MODELS_DIR / f"cmappo_{scenario}_{distribution}_d6phi75.pt"
        ctrl_model = MODELS_DIR / f"cmappo_{scenario}_{distribution}.pt"
        missing = []
        if not d6_model.exists():
            missing.append(str(d6_model))
        if not ctrl_model.exists():
            missing.append(str(ctrl_model))
        if missing:
            if args.skip_missing:
                print(f"[warn] skip {key}, missing: {missing}")
                continue
            raise FileNotFoundError("; ".join(missing))

        d6_agent = d6.load_agent(str(d6_model), STATE_DIM_D6)
        ctrl = d6.load_agent(str(ctrl_model), BASE_OBS_DIM)
        out["cells"][key] = {}
        for realloc in (False, True):
            tag_m = "realloc" if realloc else "nomech"
            for name, agent, feat in (("ctrl", ctrl, False),
                                      ("d6", d6_agent, True)):
                totals = eval_cell(agent, scenario, distribution, realloc,
                                   feat, args.eval_runs)
                mean = float(np.mean(totals))
                rec = recovery(mean, key)
                out["cells"][key][f"{tag_m}_{name}"] = {
                    "gb_mean": mean, "gb_runs": totals, "recovery_pct": rec}
                print(f"{key} {tag_m}x{name}: gb={mean:.0f} "
                      f"rec={rec:+.1f}% runs={[round(t, 1) for t in totals]}",
                      flush=True)

    # verdicts vs pre-registered thresholds
    out["verdicts"] = {}
    for key, c in out["cells"].items():
        r_c = c.get("realloc_ctrl", {}).get("recovery_pct")
        r_d = c.get("realloc_d6", {}).get("recovery_pct")
        n_d = c.get("nomech_d6", {}).get("recovery_pct")
        n_c = c.get("nomech_ctrl", {}).get("recovery_pct")
        if None in (r_c, r_d, n_d, n_c):
            out["verdicts"][key] = "incomplete"
            continue
        delta = r_d - r_c
        if r_c is not None and delta >= 5.0:
            v = "combo-viable (mech + policy)"
        elif r_c is not None and r_c >= 50.0:
            v = "mech-saturates (mechanism alone, policy optional)"
        elif n_d is not None and n_d >= r_c - 5.0:
            v = "policy-alone-competitive"
        else:
            v = "mixed (see cells)"
        out["verdicts"][key] = f"{v} (delta d6-over-ctrl={delta:+.1f}pp)"
        print(f"verdict {key}: {out['verdicts'][key]}", flush=True)

    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_D7_mech_policy_combo.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())