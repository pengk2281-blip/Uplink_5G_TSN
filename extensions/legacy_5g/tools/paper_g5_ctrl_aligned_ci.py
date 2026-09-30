# -*- coding: utf-8 -*-
"""G5 (template B) paired evidence: static SRp vs aligned production agent ctrl.

Question: at the aligned working point phi=0.75, does the SRp mechanism beat the
"do-nothing" production CMA-PPO agent (ctrl) at the same mixed traffic, with
same-seed pairing (5 seeds 42..46, 300 sf, e2e aos_cqf)?

Method:
- ctrl: production agent (artifacts/legacy_5g/models/cmappo_{scenario}.pt, 20-dim, no features) rolled
  out in the budget_constant aligned (slot0_r155) env, one deterministic run per
  seed, via r174.eval_cell semantics (R174 tool, read-only).
- SRp / base_slot0 static cells: read from R173
  artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json at the same seeds.
- Same-seed paired differences: srp-ctrl, base-ctrl, srp-base (e2e), t-95% CI.

Evidence: artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json.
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
import io
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def ci95(xs):
    n = len(xs)
    m = float(mean(xs))
    s = stdev(xs) if n > 1 else 0.0
    t = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}[n - 1] if n > 1 else 0.0
    return m, t * s / math.sqrt(n) if n > 1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--sf", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = [42] if args.smoke else args.seeds
    sf = 40 if args.smoke else args.sf

    r174 = load_tool("perturb_p1b_agent_budget_regate",
                     "perturb_p1b_agent_budget_regate.py")
    d6 = r174.d6
    ms = json.load(io.open(ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json",
                           encoding="utf-8"))
    scenarios = {"heavy_beta": "beta", "heavy_poisson": "poisson"}
    MAIN = "aos_cqf"
    out = {"protocol": {
        "probe": "G5 template-B paired evidence: SRp vs aligned ctrl @phi0.75",
        "sf": sf, "seeds": seeds, "metric": "e2e aos_cqf",
        "ctrl_model": "artifacts/legacy_5g/models/cmappo_{scenario}.pt (production, 20-dim)",
        "static_src": "R173 multiseed JSON",
        "tool": "extensions/legacy_5g/tools/paper_g5_ctrl_aligned_ci.py"}, "rows": {}}
    for sc, dist in scenarios.items():
        agent = d6.load_agent(str(r174.model_path(sc, "ctrl")), 20)
        rows = []
        for seed in seeds:
            rr = r174.eval_cell(agent, sc, dist, 0.75, "slot0_r155",
                                False, False, seed, 1, sf)[0]
            ctrl_e2e = rr["e2e_success"][MAIN]
            def stat(phi, col):
                hit = [c for c in ms["cells"] if c["scenario"] == sc
                       and c["phi"] == phi and c["col"] == col
                       and c["seed"] == seed]
                return hit[0]
            srp = stat(0.75, "srp")["e2e_success"][MAIN]
            base = stat(0.75, "base_slot0")["e2e_success"][MAIN]
            phi0 = stat(0.0, "base_slot0")["e2e_success"][MAIN]
            rows.append({"seed": seed, "ctrl_e2e": ctrl_e2e, "srp_e2e": srp,
                         "base_e2e": base, "phi0_e2e": phi0})
            print(f" {sc} seed={seed}: ctrl {ctrl_e2e} | srp {srp} | "
                  f"base {base} | phi0 {phi0}", flush=True)
        cs = [r["ctrl_e2e"] for r in rows]
        ss = [r["srp_e2e"] for r in rows]
        bs = [r["base_e2e"] for r in rows]
        dif = {
            "srp_minus_ctrl": ci95([a - b for a, b in zip(ss, cs)]),
            "base_minus_ctrl": ci95([a - b for a, b in zip(bs, cs)]),
            "srp_minus_base": ci95([a - b for a, b in zip(ss, bs)]),
            "ctrl_minus_phi0": ci95([a - b for a, b in zip(cs, [r["phi0_e2e"] for r in rows])]),
            "srp_minus_phi0": ci95([a - b for a, b in zip(ss, [r["phi0_e2e"] for r in rows])]),
        }
        rel = {"srp_vs_ctrl_pct": round(100 * (mean(ss) - mean(cs)) / mean(cs), 1),
               "ctrl_vs_phi0_pct": round(100 * (mean(cs) - mean([r["phi0_e2e"] for r in rows])) / mean([r["phi0_e2e"] for r in rows]), 1)}
        out["rows"][sc] = {"cells": rows, "means": {
            "ctrl": ci95(cs), "srp": ci95(ss), "base": ci95(bs)},
            "paired_diffs": dif, "rel_pct": rel}
        print(f" {sc}: srp-ctrl {dif['srp_minus_ctrl'][0]:+.0f}±{dif['srp_minus_ctrl'][1]:.0f} "
              f"({rel['srp_vs_ctrl_pct']:+.1f}%) | ctrl-phi0 {dif['ctrl_minus_phi0'][0]:+.0f}±{dif['ctrl_minus_phi0'][1]:.0f} "
              f"({rel['ctrl_vs_phi0_pct']:+.1f}%)", flush=True)
    (ROOT / "artifacts/legacy_5g/logs" / "g5_ctrl_aligned_ci.json").write_text(
        json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
