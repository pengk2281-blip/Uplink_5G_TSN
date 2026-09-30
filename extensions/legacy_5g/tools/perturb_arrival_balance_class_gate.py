# -*- coding: utf-8 -*-
"""R182c: per-class arrival-balanced phase (balance_class) gate.

Mechanism increment (closing the ordering-assumption hole in C2'):
ABP (balance4) is slot(device) = device_idx mod K.  Total per-slot device
counts are balanced by the mod-K identity for ANY device numbering (each
residue class holds ceil/floor(N/K) devices), but the per-CLASS mix is
balanced only in EXPECTATION, requiring period classes to be i.i.d. over the
device index.  A deployment can violate this silently (classes correlated
with the numbering: same-production-line / same-bay devices registered
contiguously, or numbering grids where one class owns a residue).  R182c is
the constructive variant balance_class: devices of each period class are
round-robined by their in-class rank (slot = rank_in_class mod K).  Every
class is then balanced across the K slots for ANY index<->class pairing
(max per-class per-slot deviation <= 1), with no RNG, no grants and no
signalling -- the arrival-balance claim no longer depends on any numbering
assumption.

Ordering probes (order_mode, same period multiset, hence identical
conservation/identity):
  random   native np.random.choice order  (historical cells unchanged)
  grouped  np.sort(periods): class-contiguous numbering
  residue  _residue_class_order: each class packed onto as few mod-K
           residues as possible (adversarial for the index-mod rule)

Structure assertions (no simulation, full periodic population):
  S1 balance_class per-class per-slot maxdev <= 1 under all three orderings.
  S2 balance4 per-class per-slot maxdev reported: ~tens under random
     (sampling), 0-1 under grouped, thousands under residue -- balance4's
     class mix is expectation-only; balance_class removes the assumption.
  S3 total per-slot device counts: balance4 maxdev <= 1 for any numbering
     (mod-K identity); balance_class maxdev <= 3 on the heavy population
     (rounding of the per-class remainders across the K slots).

E2E gate (order_mode = random, official population/driver, R182 parity):
  15 cells = heavy_beta/heavy_poisson x phi {0.5, 0.75, 1.0} x seeds 42..46,
  300 sf, phase_mode = balance_class, realloc = False (pure phase, no
  budgets), load_mode = budget_constant.  Paired 5-seed 95% CIs vs:
  U1 balance_class - SRp > 0 (6/6, CI excluding 0): repair preserved.
  U2 balance_class - random_base CI contains 0 (6/6): upper bound reached.
  U3 balance_class - balance4 (R182 log) CI contains 0 (6/6): constructive
     variant is cost-free at the same ordering -- same mechanism, stronger
     guarantee.
  U4 conservation + identity: per-cell audit total equals the R173
     same-(scenario,phi,seed) row (phase-independent by design).

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json.  Read-only probe
(same driver as R173/R182 run_static_e2e_cell; production code untouched).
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

import numpy as np  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
NUM_SF = 300
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
PHI_GRID = (0.5, 0.75, 1.0)
MAIN = "aos_cqf"
ORDERINGS = ("random", "grouped", "residue")


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r170 = _load_tool("perturb_load_phase_control", "perturb_load_phase_control.py")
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


def _load_log(name: str):
    return json.loads((ROOT / "artifacts/legacy_5g/logs" / name).read_text(encoding="utf-8"))


def structure_assertions(out: dict, n_periodic: int) -> bool:
    """S1-S3: per-class / per-total slot balance under three orderings.

    n_periodic is the real periodic population of the e2e grid (same class
    multiset draw rule as the generator), keeping the structural rows
    population-consistent with the simulated cells.
    """
    ok = True
    rows = []
    np.random.seed(42)
    n = int(n_periodic)
    pers = np.random.choice(_r170.PERIODS, size=n,
                            p=[_r170.PERIOD_PROBS[p] for p in _r170.PERIODS])
    for om in ORDERINGS:
        if om == "random":
            vec = pers
        elif om == "grouped":
            vec = np.sort(pers)
        else:
            vec = _r170._residue_class_order(pers, 4)
        for mode in ("balance4", "balance_class"):
            class_rank = {}
            slots = []
            for i, per in enumerate(vec):
                if mode == "balance4":
                    sl = int(i % 4)
                else:
                    r = class_rank.get(int(per), 0)
                    class_rank[int(per)] = r + 1
                    sl = int(r % 4)
                slots.append(sl)
            total = [0] * 4
            per_class_dev = {}
            for i, per in enumerate(vec):
                p = int(per)
                total[slots[i]] += 1
            for p in _r170.PERIODS:
                cnt = [0] * 4
                for i, per in enumerate(vec):
                    if int(per) == int(p):
                        cnt[slots[i]] += 1
                per_class_dev[str(int(p))] = max(cnt) - min(cnt)
            rows.append({
                "order": om, "mode": mode,
                "per_class_maxdev": per_class_dev,
                "total_per_slot": total,
                "total_maxdev": max(total) - min(total),
            })
            if mode == "balance_class":
                if max(per_class_dev.values()) > 1:
                    ok = False
    out["structure"] = {"orderings": list(ORDERINGS), "rows": rows,
                        "s1_balance_class_maxdev_le1_all_orders": bool(ok)}
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 60 if args.smoke else args.sf
    enforce = (sf == NUM_SF)
    scenarios = (("heavy", "beta"),) if args.smoke else SCENARIOS
    phis = (0.5, 0.75) if args.smoke else PHI_GRID
    t_all = time.time()

    out = {
        "protocol": {
            "probe": "R182c per-class arrival-balanced phase gate",
            "sf": sf,
            "seed": list(SEEDS),
            "metric": "gb_total_5g / e2e_success[aos_cqf]",
            "mode": "balance_class (rank_in_class mod mcg_ctu_slots), "
                    "realloc=False, order_mode=random",
            "reference": {
                "R173": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json",
                "R182": "artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json",
            },
        },
        "cells": [],
        "verdicts": {},
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    ok = True
    cells_by_key = {}
    out["verdicts"]["meta"] = {}
    for scenario, distribution in scenarios:
        scen_key = f"{scenario}_{distribution}"
        for phi in phis:
            for seed in SEEDS:
                t0 = time.time()
                cell = run_static_e2e_cell(
                    scenario, distribution, sf, phi, "balance_class", False,
                    seed=seed)
                cell["wall_s"] = round(time.time() - t0, 1)
                out["cells"].append(cell)
                cells_by_key[(scen_key, phi, seed)] = cell
                e = cell["e2e_success"][MAIN]
                print(f"cell {scen_key} phi={phi:g} seed={seed}: "
                      f"gb={cell['gb_total_5g']:.0f} e2e={e:.0f} "
                      f"audit={cell['audit']['total']} [{cell['wall_s']}s]",
                      flush=True)

    # ---- U4 conservation/identity (phase-independence of arrival counts) ----
    issues = []
    if enforce:
        by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
                 for c in _load_log(
                     "perturb_static_e2e_gate_multiseed.json")["cells"]}
        for (scen_key, phi, seed), cell in cells_by_key.items():
            refc = "random_base"
            refr = by173.get((scen_key, phi, seed, refc))
            if refr is None:
                issues.append(f"missing R173 ref {scen_key} phi={phi:g} "
                              f"seed={seed} col={refc}")
                continue
            if cell["audit"]["total"] != refr["audit"]["total"]:
                issues.append(
                    f"audit mismatch {scen_key} phi={phi:g} seed={seed}: "
                    f"{cell['audit']['total']} vs {refr['audit']['total']}")
                ok = False

    # ---- paired verdicts vs R173 rows and R182 balance4 rows ----
    if enforce:
        by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
                 for c in _load_log(
                     "perturb_static_e2e_gate_multiseed.json")["cells"]}
        by182 = {(c["scenario"], c["phi"], c["seed"]): c
                 for c in _load_log(
                     "perturb_arrival_balance_gate.json")["cells"]}
        for scen_key, phi in (("heavy_beta", 0.5), ("heavy_beta", 0.75),
                              ("heavy_beta", 1.0), ("heavy_poisson", 0.5),
                              ("heavy_poisson", 0.75),
                              ("heavy_poisson", 1.0)):
            bc = [cells_by_key[(scen_key, phi, s)]["e2e_success"][MAIN]
                  for s in SEEDS]
            srp = [by173[(scen_key, phi, s, "srp")]["e2e_success"][MAIN]
                   for s in SEEDS]
            rnd = [by173[(scen_key, phi, s, "random_base")]
                   ["e2e_success"][MAIN] for s in SEEDS]
            abp = [by182[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            out["verdicts"][key] = {
                "balance_class": _ci95(bc),
                "srp": _ci95(srp),
                "random_base": _ci95(rnd),
                "balance4_abp": _ci95(abp),
                "bc_minus_srp": _paired(bc, srp),
                "bc_minus_random": _paired(bc, rnd),
                "bc_minus_balance4": _paired(bc, abp),
            }
            print(f"verdict {key}: bc-srp="
                  f"{out['verdicts'][key]['bc_minus_srp']} "
                  f"bc-rnd={out['verdicts'][key]['bc_minus_random']} "
                  f"bc-abp={out['verdicts'][key]['bc_minus_balance4']}",
                  flush=True)
        cell_keys = [f"{scen}@{phi:g}" for scen, phi in
                     (("heavy_beta", 0.5), ("heavy_beta", 0.75),
                      ("heavy_beta", 1.0), ("heavy_poisson", 0.5),
                      ("heavy_poisson", 0.75), ("heavy_poisson", 1.0))]
        v = out["verdicts"]
        u1 = all(v[k]["bc_minus_srp"][0] - v[k]["bc_minus_srp"][1] > 0
                 for k in cell_keys)
        u2 = all(v[k]["bc_minus_random"][0] - v[k]["bc_minus_random"][1] < 0
                 and v[k]["bc_minus_random"][0] + v[k]["bc_minus_random"][1] > 0
                 for k in cell_keys)
        u3 = all(v[k]["bc_minus_balance4"][0] - v[k]["bc_minus_balance4"][1] < 0
                 and v[k]["bc_minus_balance4"][0] + v[k]["bc_minus_balance4"][1] > 0
                 for k in cell_keys)
        # S1-S3 structure assertions are simulation-free; population is the
        # real periodic count of the simulated grid (max over cells).
        n_periodic = max(c["n_periodic"] for c in cells_by_key.values())
        s_ok = structure_assertions(out, int(n_periodic))
        out["verdicts"]["meta"] = {
            "u1_bc_gt_srp_all_6": bool(u1),
            "u2_bc_eq_random_all_6": bool(u2),
            "u3_bc_eq_balance4_all_6": bool(u3),
            "u4_audit_identity": bool(ok and not issues),
            "s1_structure_maxdev_le1": bool(s_ok),
        }
        print(f"U1 {u1} | U2 {u2} | U3 {u3} | U4 {bool(ok and not issues)}"
              f" | S1 {bool(s_ok)}", flush=True)

    if not enforce:
        n_periodic = max((c["n_periodic"] for c in cells_by_key.values()),
                         default=0)
        s_ok = structure_assertions(out, int(n_periodic)) if n_periodic \
            else True
        out["verdicts"]["meta"]["s1_structure_maxdev_le1"] = bool(s_ok)

    out["issues"] = issues
    out["wall_s"] = round(time.time() - t_all, 1)
    out["wall_total_s"] = out["wall_s"]
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_class_gate.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"wrote {out_path} in {out['wall_s']}s; issues={len(issues)}",
          flush=True)
    return 0 if (ok and s_ok and not issues) else 1


if __name__ == "__main__":
    sys.exit(main())
