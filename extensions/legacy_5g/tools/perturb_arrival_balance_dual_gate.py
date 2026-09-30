# -*- coding: utf-8 -*-
"""R182e: dual-balanced constructive phase (balance_dual) gate.

Mechanism increment (closing the residual-structure hole in C2'):
  balance4  (ABP)       slot = device_idx mod K        -> TOTAL deviation <= 1
                                                          (F1), class mix only in
                                                          expectation (F2 fails).
  balance_class (R182c) slot = rank_in_class mod K      -> per-class deviation
                                                          <= 1 (F2), totals may
                                                          deviate up to K-1 (F1
                                                          in the weak sense).
  balance_dual (R182e)  per-class round-robin + least-loaded greedy on each
                        class's residual devices        -> F1 AND F2 SIMULTANEOUSLY
                                                          (per-class <= 1 AND
                                                          total <= 1), any
                                                          device ordering, no RNG.

E2E grid (read-only, R173/R182/R182c driver):
  A) official random ordering: heavy_beta/heavy_poisson x phi {0.5, 0.75, 1.0}
     x seeds 42..46, 300 sf, phase_mode = balance_dual, realloc = False
     (30 cells) -> paired vs R173 srp/random_base, R182 balance4, R182c
     balance_class:  U1 dual > SRp (6/6 CI excl 0), U2 dual == random (6/6),
     U3 dual == balance4 (6/6), U4 dual == balance_class (6/6) - the
     strengthened rule is a COST-FREE member of the same mechanism family.
  B) residue ordering (adversarial for balance4): heavy_beta/heavy_poisson x
     phi {0.75, 1.0} x seeds 42..46 (20 cells) -> paired vs the R182c residue
     probe rows: U5 dual_res - balance4_res positive (mechanism value where
     class mix matters), U6 dual_res == balance_class_res (6 cells CI contains
     0), U7 dual_res == random official (ordering-invariant upper bound).
  U8 conservation/identity: audit totals equal R173 same-(scenario,phi,seed)
  rows.

Structure assertions (no simulation):
  S1 per-class AND total per-slot maxdev <= 1 for balance_dual under
     random/grouped/residue on the real periodic population.
  S2 population-robustness sweep: class sizes n = 1..400 (every size) x 3
     orderings x 20 draws each, asserting the same two bounds.
  S3 contrast rows (balance4 / balance_class) recorded on the same
     populations.

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json.  Read-only probe.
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
PHIS_A = (0.5, 0.75, 1.0)
PHIS_B = (0.75, 1.0)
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


def _load_log(name: str) -> dict:
    return json.loads((ROOT / "artifacts/legacy_5g/logs" / name).read_text(encoding="utf-8"))


def _slot_stats(periods: "np.ndarray", k: int, mode: str) -> dict:
    n = int(periods.size)
    slots = np.empty(n, dtype=int)
    if mode == "balance4":
        slots = np.arange(n) % k
    elif mode == "balance_class":
        rank: dict = {}
        for i in range(n):
            p = int(periods[i])
            r = rank.get(p, 0)
            rank[p] = r + 1
            slots[i] = int(r % k)
    elif mode == "balance_dual":
        slots = _r170._dual_balanced_slots(periods, k)
    else:
        raise ValueError(mode)
    total = [0] * k
    per = {p: [0] * k for p in _r170.PERIODS}
    for i in range(n):
        p = int(periods[i])
        total[int(slots[i])] += 1
        per[p][int(slots[i])] += 1
    return {
        "per_class_maxdev": {str(p): max(v) - min(v)
                             for p, v in per.items()},
        "total_per_slot": total,
        "total_maxdev": max(total) - min(total),
    }


def structure_assertions(out: dict, n_periodic: int) -> bool:
    """S1 real population + S2 population sweep + S3 contrast rows."""
    ok = True
    np.random.seed(42)
    rows = []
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
        for mode in ("balance4", "balance_class", "balance_dual"):
            st = _slot_stats(vec, 4, mode)
            st["order"] = om
            st["mode"] = mode
            rows.append(st)
            if mode == "balance_dual":
                if st["total_maxdev"] > 1 or max(st["per_class_maxdev"].values()) > 1:
                    ok = False
    # S2: every population size 1..400, three orderings, 20 draws each.
    sweep_ok = True
    rng = np.random.RandomState(20260904)
    worst_dual = {"total_maxdev": 0, "per_class_maxdev": 0}
    for n_size in range(1, 401):
        for _d in range(20):
            vec = rng.choice(_r170.PERIODS, size=n_size,
                             p=[_r170.PERIOD_PROBS[p]
                                for p in _r170.PERIODS])
            for om in ORDERINGS:
                v = (vec if om == "random"
                     else np.sort(vec) if om == "grouped"
                     else _r170._residue_class_order(vec, 4))
                st = _slot_stats(v, 4, "balance_dual")
                worst_dual["total_maxdev"] = max(
                    worst_dual["total_maxdev"], st["total_maxdev"])
                worst_dual["per_class_maxdev"] = max(
                    worst_dual["per_class_maxdev"],
                    max(st["per_class_maxdev"].values()))
                if (st["total_maxdev"] > 1
                        or max(st["per_class_maxdev"].values()) > 1):
                    sweep_ok = False
    out["structure"] = {
        "orderings": list(ORDERINGS), "rows": rows,
        "population_sweep": {
            "sizes": "1..400 x 20 draws x 3 orderings",
            "worst_total_maxdev": worst_dual["total_maxdev"],
            "worst_per_class_maxdev": worst_dual["per_class_maxdev"],
        },
        "s1_dual_balanced_maxdev_le1_real_pop": bool(ok),
        "s2_dual_balanced_maxdev_le1_pop_sweep": bool(sweep_ok),
    }
    return bool(ok and sweep_ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 60 if args.smoke else args.sf
    enforce = (sf == NUM_SF)
    scenarios = (("heavy", "beta"),) if args.smoke else SCENARIOS
    phis_a = (0.5, 0.75) if args.smoke else PHIS_A
    t_all = time.time()

    out = {
        "protocol": {
            "probe": "R182e dual-balanced constructive phase gate",
            "sf": sf,
            "seed": list(SEEDS),
            "metric": "gb_total_5g / e2e_success[aos_cqf]",
            "mode": ("balance_dual (per-class round-robin + least-loaded "
                     "residual greedy), realloc=False, order_mode=random/"
                     "residue"),
            "reference": {
                "R173": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json",
                "R182": "artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json",
                "R182c": "artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json",
                "R182c_probe": "artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json",
            },
        },
        "cells": [],
        "verdicts": {},
        "issues": [],
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    cells_by_key = {}
    # Part A: official random ordering, full phi grid.
    for scenario, distribution in scenarios:
        scen_key = f"{scenario}_{distribution}"
        for phi in phis_a:
            for seed in SEEDS:
                t0 = time.time()
                cell = run_static_e2e_cell(
                    scenario, distribution, sf, phi, "balance_dual", False,
                    seed=seed, order_mode="random")
                cell["wall_s"] = round(time.time() - t0, 1)
                cell["order"] = "random"
                out["cells"].append(cell)
                cells_by_key[("random", scen_key, phi, seed)] = cell
                print(f"cell A {scen_key} phi={phi:g} seed={seed}: "
                      f"e2e={cell['e2e_success'][MAIN]:.0f} "
                      f"[{cell['wall_s']}s]", flush=True)
    # Part B: residue ordering (adversarial), phi {0.75, 1.0}.
    for scenario, distribution in scenarios:
        scen_key = f"{scenario}_{distribution}"
        for phi in PHIS_B:
            for seed in SEEDS:
                t0 = time.time()
                cell = run_static_e2e_cell(
                    scenario, distribution, sf, phi, "balance_dual", False,
                    seed=seed, order_mode="residue")
                cell["wall_s"] = round(time.time() - t0, 1)
                cell["order"] = "residue"
                out["cells"].append(cell)
                cells_by_key[("residue", scen_key, phi, seed)] = cell
                print(f"cell B {scen_key} phi={phi:g} seed={seed}: "
                      f"e2e={cell['e2e_success'][MAIN]:.0f} "
                      f"[{cell['wall_s']}s]", flush=True)

    issues = []
    ok = True
    if enforce:
        by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
                 for c in _load_log(
                     "perturb_static_e2e_gate_multiseed.json")["cells"]}
        by182 = {(c["scenario"], c["phi"], c["seed"]): c
                 for c in _load_log(
                     "perturb_arrival_balance_gate.json")["cells"]}
        by182c = {(c["scenario"], c["phi"], c["seed"]): c
                  for c in _load_log(
                      "perturb_arrival_balance_class_gate.json")["cells"]}
        probe = _load_log("perturb_arrival_ordering_probe.json")
        probe_by = {(c["scenario"], c["phi"], c["phase_mode"], c["seed"]): c
                    for c in probe["cells"]}

        # U8 audit identity: phase-independent totals vs R173 rows.
        for key, cell in cells_by_key.items():
            order, scen_key, phi, seed = key
            ref = by173.get((scen_key, phi, seed, "random_base"))
            if ref is None:
                issues.append(f"missing R173 ref {scen_key} phi={phi:g} "
                              f"seed={seed}")
                ok = False
                continue
            if cell["audit"]["total"] != ref["audit"]["total"]:
                issues.append(
                    f"audit mismatch {scen_key} phi={phi:g} seed={seed}: "
                    f"{cell['audit']['total']} vs {ref['audit']['total']}")
                ok = False

        # Paired verdicts.
        v = out["verdicts"]
        for scen_key, phi in (("heavy_beta", 0.5), ("heavy_beta", 0.75),
                              ("heavy_beta", 1.0), ("heavy_poisson", 0.5),
                              ("heavy_poisson", 0.75),
                              ("heavy_poisson", 1.0)):
            d = [cells_by_key[("random", scen_key, phi, s)]
                 ["e2e_success"][MAIN] for s in SEEDS]
            srp = [by173[(scen_key, phi, s, "srp")]["e2e_success"][MAIN]
                   for s in SEEDS]
            rnd = [by173[(scen_key, phi, s, "random_base")]
                   ["e2e_success"][MAIN] for s in SEEDS]
            abp = [by182[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            bc = [by182c[(scen_key, phi, s)]["e2e_success"][MAIN]
                  for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            v[key] = {
                "balance_dual": _ci95(d),
                "srp": _ci95(srp),
                "random_base": _ci95(rnd),
                "balance4_abp": _ci95(abp),
                "balance_class": _ci95(bc),
                "dual_minus_srp": _paired(d, srp),
                "dual_minus_random": _paired(d, rnd),
                "dual_minus_balance4": _paired(d, abp),
                "dual_minus_balance_class": _paired(d, bc),
            }
            print(f"verdict A {key}: d-srp="
                  f"{v[key]['dual_minus_srp']} d-rnd={v[key]['dual_minus_random']} "
                  f"d-abp={v[key]['dual_minus_balance4']} "
                  f"d-bc={v[key]['dual_minus_balance_class']}", flush=True)
        for scen_key, phi in (("heavy_beta", 0.75), ("heavy_beta", 1.0),
                              ("heavy_poisson", 0.75),
                              ("heavy_poisson", 1.0)):
            d = [cells_by_key[("residue", scen_key, phi, s)]
                 ["e2e_success"][MAIN] for s in SEEDS]
            b4r = [probe_by[(scen_key, phi, "balance4", s)]
                   ["e2e_success"][MAIN] for s in SEEDS]
            bcr = [probe_by[(scen_key, phi, "balance_class", s)]
                   ["e2e_success"][MAIN] for s in SEEDS]
            bcr_o = [by182c[(scen_key, phi, s)]["e2e_success"][MAIN]
                     for s in SEEDS]
            rnd = [by173[(scen_key, phi, s, "random_base")]
                   ["e2e_success"][MAIN] for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            v["res_" + key] = {
                "balance_dual": _ci95(d),
                "residue_balance4": _ci95(b4r),
                "residue_balance_class": _ci95(bcr),
                "random_base": _ci95(rnd),
                "dual_res_minus_b4_res": _paired(d, b4r),
                "dual_res_minus_bc_res": _paired(d, bcr),
                "dual_res_minus_bc_random": _paired(d, bcr_o),
                "dual_res_minus_random": _paired(d, rnd),
            }
            print(f"verdict B {key}: d-b4="
                  f"{v['res_' + key]['dual_res_minus_b4_res']} "
                  f"d-bc={v['res_' + key]['dual_res_minus_bc_res']} "
                  f"d-rnd={v['res_' + key]['dual_res_minus_random']}",
                  flush=True)

        def ci_excl0(diff):
            return diff[0] - diff[1] > 0 or diff[0] + diff[1] < 0

        def ci_has0(diff):
            return not ci_excl0(diff)

        keys6 = [f"{s}@{p:g}" for s, p in
                 (("heavy_beta", 0.5), ("heavy_beta", 0.75),
                  ("heavy_beta", 1.0), ("heavy_poisson", 0.5),
                  ("heavy_poisson", 0.75), ("heavy_poisson", 1.0))]
        keys4 = [f"{s}@{p:g}" for s, p in
                 (("heavy_beta", 0.75), ("heavy_beta", 1.0),
                  ("heavy_poisson", 0.75), ("heavy_poisson", 1.0))]
        u1 = all(ci_excl0(v[k]["dual_minus_srp"]) and
                 v[k]["dual_minus_srp"][0] > 0 for k in keys6)
        u2 = all(ci_has0(v[k]["dual_minus_random"]) for k in keys6)
        u3 = all(ci_has0(v[k]["dual_minus_balance4"]) for k in keys6)
        u4 = all(ci_has0(v[k]["dual_minus_balance_class"]) for k in keys6)
        u5 = all(v["res_" + k]["dual_res_minus_b4_res"][0] > 0
                 for k in keys4)
        u5sig = [k for k in keys4
                 if ci_excl0(v["res_" + k]["dual_res_minus_b4_res"])
                 and v["res_" + k]["dual_res_minus_b4_res"][0] > 0]
        u6 = all(ci_has0(v["res_" + k]["dual_res_minus_bc_res"])
                 for k in keys4)
        u7 = all(ci_has0(v["res_" + k]["dual_res_minus_random"])
                 for k in keys4)
        n_periodic = max(c["n_periodic"] for c in cells_by_key.values())
        s_ok = structure_assertions(out, int(n_periodic))
        out["verdicts"]["meta"] = {
            "u1_dual_gt_srp_all_6": bool(u1),
            "u2_dual_eq_random_all_6": bool(u2),
            "u3_dual_eq_balance4_all_6": bool(u3),
            "u4_dual_eq_balance_class_all_6": bool(u4),
            "u5_dual_res_gt_b4_res_direction_4of4": bool(u5),
            "u5_dual_res_gt_b4_res_possig_cells": u5sig,
            "u6_dual_res_eq_bc_res_all_4": bool(u6),
            "u7_dual_res_eq_random_all_4": bool(u7),
            "u8_audit_identity": bool(ok and not issues),
            "s1_structure_maxdev_le1_real_pop": bool(
                out["structure"]["s1_dual_balanced_maxdev_le1_real_pop"]),
            "s2_structure_maxdev_le1_pop_sweep": bool(
                out["structure"]["s2_dual_balanced_maxdev_le1_pop_sweep"]),
        }
        print(f"U1 {u1} | U2 {u2} | U3 {u3} | U4 {u4} | U5 {u5} "
              f"({u5sig}) | U6 {u6} | U7 {u7} | U8 {bool(ok and not issues)} "
              f"| S1 {bool(s_ok)}", flush=True)

    if not enforce:
        n_periodic = max((c["n_periodic"]
                          for c in cells_by_key.values()), default=0)
        s_ok = structure_assertions(out, int(n_periodic)) if n_periodic \
            else True
        out["verdicts"]["meta"] = {
            "s1_structure_maxdev_le1_real_pop": bool(
                out.get("structure", {}).get(
                    "s1_dual_balanced_maxdev_le1_real_pop", False)),
            "s2_structure_maxdev_le1_pop_sweep": bool(
                out.get("structure", {}).get(
                    "s2_dual_balanced_maxdev_le1_pop_sweep", False)),
        }
    out["issues"] = issues
    out["wall_s"] = round(time.time() - t_all, 1)
    out["wall_total_s"] = out["wall_s"]
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_dual_gate.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"wrote {out_path} in {out['wall_s']}s; issues={len(issues)}",
          flush=True)
    return 0 if (ok and s_ok and not issues) else 1


if __name__ == "__main__":
    sys.exit(main())