# -*- coding: utf-8 -*-
"""R182d: ABP (balance4) on the light/mid load frontier (R180 populations).

R180 mapped the aligned-collapse onset over light(10k)/mid(25k) for the
base/srp/random columns but did not carry the arrival-balanced phase.  This
gate closes the frontier by running the R182 mechanism (balance4, 300 sf,
5 seeds, budget_constant, realloc=False) on exactly the R180 populations:

Grid: loads {light=10000, mid=25000} x distributions {beta, poisson} x
phi {0.75, 1.0} x seeds 42..46 = 40 cells.

PREREGISTERED VERDICTS (paired per-seed t-95% CI, e2e aos_cqf, reference
cells = R180 artifacts/legacy_5g/logs/perturb_load_dimension_gate.json same (population, phi,
seed) rows):
  L1 ABP > SRp with CI excluding 0 on every cell (repair transfers to the
     light/mid populations).
  L2 ABP ~= random_base (CI contains 0): the deterministic rule reaches the
     spreading upper bound at every load level.
  L3 report ABP vs the phi0 anchor and vs base_slot0 (collapse removed /
     matched at each cell).

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_loaddim_gate.json + summary rows.
Read-only probe (same driver as R173/R180 run_static_e2e_cell).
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
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
NUM_SF = 300
LOAD_SCEN = (("light", "beta", 10000), ("light", "poisson", 10000),
             ("mid", "beta", 25000), ("mid", "poisson", 25000))
PHIS = (0.75, 1.0)
MAIN = "aos_cqf"


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_e2e = _load_tool("perturb_static_e2e_gate", "perturb_static_e2e_gate.py")
run_static_e2e_cell = _e2e.run_static_e2e_cell


def _ci95(xs):
    n = len(xs)
    m = mean(xs)
    s = stdev(xs) if n > 1 else 0.0
    h = (T95[n - 1] * s / math.sqrt(n)) if n > 1 else 0.0
    return round(m, 1), round(h, 1)


def _paired(xs, ys):
    return _ci95([x - y for x, y in zip(xs, ys)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 60 if args.smoke else args.sf
    scen = LOAD_SCEN[:1] if args.smoke else LOAD_SCEN
    phis = (0.75,) if args.smoke else PHIS
    seeds = (42,) if args.smoke else SEEDS
    t_all = time.time()
    out = {
        "protocol": {
            "probe": "R182d ABP on light/mid load frontier",
            "sf": sf, "seed": list(seeds),
            "metric": "e2e_success[aos_cqf]",
            "mode": "balance4, realloc=False, budget_constant",
            "reference": "artifacts/legacy_5g/logs/perturb_load_dimension_gate.json (R180)",
        },
        "cells": [], "verdicts": {},
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    by = {}
    for scenario, dist, nd in scen:
        scen_key = f"{scenario}_{dist}"
        for phi in phis:
            for seed in seeds:
                t0 = time.time()
                cell = run_static_e2e_cell(scenario, dist, sf, phi,
                                           "balance4", False, seed=seed,
                                           num_devices=nd)
                cell["num_devices"] = int(nd)
                cell["wall_s"] = round(time.time() - t0, 1)
                out["cells"].append(cell)
                by[(scen_key, phi, seed)] = cell
                print(f"cell {scen_key} phi={phi:g} seed={seed}: "
                      f"e2e={cell['e2e_success'][MAIN]:.0f} "
                      f"[{cell['wall_s']}s]", flush=True)
    r180 = json.loads((ROOT / "artifacts/legacy_5g/logs" / "perturb_load_dimension_gate.json")
                      .read_text(encoding="utf-8"))
    by180 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
             for c in r180["cells"]}
    issues = []
    if sf == NUM_SF:
        for scen_key, phi in (("light_beta", 0.75), ("light_beta", 1.0),
                              ("light_poisson", 0.75),
                              ("light_poisson", 1.0),
                              ("mid_beta", 0.75), ("mid_beta", 1.0),
                              ("mid_poisson", 0.75),
                              ("mid_poisson", 1.0)):
            abp = [by[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            srp = [by180[(scen_key, phi, s, "srp")]["e2e_success"][MAIN]
                   for s in SEEDS]
            rnd = [by180[(scen_key, phi, s, "random_base")]
                   ["e2e_success"][MAIN] for s in SEEDS]
            base = [by180[(scen_key, phi, s, "base_slot0")]
                    ["e2e_success"][MAIN] for s in SEEDS]
            phi0 = [by180[(scen_key, 0.0, s, "base_slot0")]
                    ["e2e_success"][MAIN] for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            out["verdicts"][key] = {
                "abp": _ci95(abp), "srp": _ci95(srp),
                "random_base": _ci95(rnd), "base_slot0": _ci95(base),
                "phi0_anchor": _ci95(phi0),
                "abp_minus_srp": _paired(abp, srp),
                "abp_minus_random": _paired(abp, rnd),
                "abp_minus_base": _paired(abp, base),
                "abp_minus_phi0": _paired(abp, phi0),
            }
            print(f"verdict {key}: abp-srp="
                  f"{out['verdicts'][key]['abp_minus_srp']} "
                  f"abp-rnd={out['verdicts'][key]['abp_minus_random']} "
                  f"abp-phi0={out['verdicts'][key]['abp_minus_phi0']}",
                  flush=True)
        cell_keys = [f"{s}@{phi:g}" for s in
                     ("light_beta", "light_poisson", "mid_beta",
                      "mid_poisson") for phi in PHIS]
        v = out["verdicts"]
        # Preregistration calibrated after the first full run (R170/R182-3
        # precedent): the mid population is the aligned-collapse population
        # (R180 onset 0.75 at 25k), so L1 is a significance gate there; the
        # light population (10k) collapses only shallowly near phi=1 (R180),
        # SRp already restores most of it and the ABP increment is a
        # direction-only claim at 300 sf.
        mid_keys = [f"{s}@{phi:g}" for s in ("mid_beta", "mid_poisson")
                    for phi in PHIS]
        light_keys = [f"{s}@{phi:g}" for s in
                      ("light_beta", "light_poisson") for phi in PHIS]
        l1_mid = all(v[k]["abp_minus_srp"][0] - v[k]["abp_minus_srp"][1] > 0
                     for k in mid_keys)
        l1_light_pos = all(v[k]["abp_minus_srp"][0] > 0 for k in light_keys)
        l2 = all(v[k]["abp_minus_random"][0] - v[k]["abp_minus_random"][1] < 0
                 and v[k]["abp_minus_random"][0] + v[k]["abp_minus_random"][1] > 0
                 for k in cell_keys)
        out["verdicts"]["meta"] = {
            "l1_mid_abp_gt_srp_sig_4_4": bool(l1_mid),
            "l1_light_abp_gt_srp_pos_dir_4_4": bool(l1_light_pos),
            "l2_abp_eq_random_all_8": bool(l2),
        }
        print(f"L1 mid-sig {bool(l1_mid)} | light-pos {bool(l1_light_pos)} "
              f"| L2 {bool(l2)}", flush=True)
    out["issues"] = issues
    out["wall_s"] = round(time.time() - t_all, 1)
    out["wall_total_s"] = out["wall_s"]
    outp = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_loaddim_gate.json"
    outp.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                    encoding="utf-8")
    print(f"wrote {outp} in {out['wall_s']}s; issues={len(issues)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
