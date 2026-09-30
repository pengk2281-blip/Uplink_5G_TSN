# -*- coding: utf-8 -*-
"""R182c ordering-robustness e2e probe (residue ordering).

balance4 (ABP, slot = device_idx mod K) balances total per-slot device
counts for ANY numbering (mod-K identity) but balances the per-CLASS mix
only when classes are i.i.d. over the index.  balance_class (R182c) balances
per-class counts constructively for ANY numbering.  This probe measures the
e2e consequence of the adversarial "residue" numbering (each period class
packed onto as few mod-K residues as possible):

Grid: heavy_beta/heavy_poisson x phi {0.75, 1.0} x seeds 42..46, 300 sf,
order_mode = residue, mode in {balance4, balance_class}, realloc = False.
40 cells (~4-6 min on the reference workstation).

Paired 5-seed 95% CIs (paired within the residue order, same seed):
  P1 residue balance_class - residue balance4: if the class-mix imbalance of
     balance4 converts to an e2e cost this is positive and CI-excluding 0;
     if the total-count identity is the sufficient lever under the CQF/AoS
     bridge, CI contains 0 (mechanism statement: per-class balance is a
     cost-free constructive strengthening at this bridge).
  P2 residue balance_class - official random-order balance_class (R182c main
     gate cells, same seed): order-invariance of the constructive rule.
  P3 residue balance4 - official random-order balance4 (R182 cells): how far
     the adversarial numbering moves the index-mod rule from its own
     random-order behaviour.

Evidence: artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json.  Read-only probe.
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
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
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
    scenarios = (("heavy", "beta"),) if args.smoke else SCENARIOS
    phis = (0.75,) if args.smoke else PHIS
    t_all = time.time()
    out = {
        "protocol": {
            "probe": "R182c ordering-robustness e2e probe (residue)",
            "sf": sf, "seed": list(SEEDS),
            "metric": "e2e_success[aos_cqf]",
            "modes": ["balance4", "balance_class"],
            "order": "residue (classes packed onto few mod-4 residues)",
        },
        "cells": [], "verdicts": {},
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    by = {}
    for scenario, distribution in scenarios:
        scen_key = f"{scenario}_{distribution}"
        for phi in phis:
            for mode in ("balance4", "balance_class"):
                for seed in SEEDS:
                    t0 = time.time()
                    cell = run_static_e2e_cell(
                        scenario, distribution, sf, phi, mode, False,
                        seed=seed, order_mode="residue")
                    cell["wall_s"] = round(time.time() - t0, 1)
                    out["cells"].append(cell)
                    by[(scen_key, phi, mode, seed)] = cell
                    print(f"cell {scen_key} phi={phi:g} {mode} seed={seed}: "
                          f"e2e={cell['e2e_success'][MAIN]:.0f} "
                          f"[{cell['wall_s']}s]", flush=True)
    # official random-order references
    d182 = json.loads((ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_gate.json")
                      .read_text(encoding="utf-8"))
    by182 = {(c["scenario"], c["phi"], c["seed"]): c
             for c in d182["cells"]}
    d182c = json.loads(
        (ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_class_gate.json")
        .read_text(encoding="utf-8"))
    by182c = {(c["scenario"], c["phi"], c["seed"]): c
              for c in d182c["cells"]}
    issues = []
    if sf == NUM_SF:
        for scen_key, phi in (("heavy_beta", 0.75), ("heavy_beta", 1.0),
                              ("heavy_poisson", 0.75),
                              ("heavy_poisson", 1.0)):
            b4 = [by[(scen_key, phi, "balance4", s)]["e2e_success"][MAIN]
                  for s in SEEDS]
            bc = [by[(scen_key, phi, "balance_class", s)]
                  ["e2e_success"][MAIN] for s in SEEDS]
            abp = [by182[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            bcr = [by182c[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            out["verdicts"][key] = {
                "residue_balance4": _ci95(b4),
                "residue_balance_class": _ci95(bc),
                "random_balance4_abp": _ci95(abp),
                "random_balance_class": _ci95(bcr),
                "p1_residue_bc_minus_b4": _paired(bc, b4),
                "p2_residue_bc_minus_random_bc": _paired(bc, bcr),
                "p3_residue_b4_minus_random_b4": _paired(b4, abp),
            }
            print(f"verdict {key}: p1={out['verdicts'][key]['p1_residue_bc_minus_b4']} "
                  f"p2={out['verdicts'][key]['p2_residue_bc_minus_random_bc']} "
                  f"p3={out['verdicts'][key]['p3_residue_b4_minus_random_b4']}",
                  flush=True)
        v = out["verdicts"]
        p1pos = [k for k in v
                 if v[k]["p1_residue_bc_minus_b4"][0]
                 - v[k]["p1_residue_bc_minus_b4"][1] > 0]
        p2_eq = all(v[k]["p2_residue_bc_minus_random_bc"][0]
                    - v[k]["p2_residue_bc_minus_random_bc"][1] < 0
                    and v[k]["p2_residue_bc_minus_random_bc"][0]
                    + v[k]["p2_residue_bc_minus_random_bc"][1] > 0
                    for k in v)
        out["verdicts"]["meta"] = {
            "p1_cells_bc_gt_b4_possig": p1pos,
            "p2_bc_order_invariant_all_4": bool(p2_eq),
        }
        print(f"P1 positive cells: {p1pos} | P2 {bool(p2_eq)}", flush=True)
    out["issues"] = issues
    out["wall_s"] = round(time.time() - t_all, 1)
    out["wall_total_s"] = out["wall_s"]
    outp = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_ordering_probe.json"
    outp.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                    encoding="utf-8")
    print(f"wrote {outp} in {out['wall_s']}s; issues={len(issues)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
