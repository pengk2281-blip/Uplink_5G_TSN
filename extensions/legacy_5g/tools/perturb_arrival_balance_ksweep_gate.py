# -*- coding: utf-8 -*-
"""R184: K / period-universe / census / numbering generalization of the family.

Context (C2' mechanism claim, template B): the F1/F2/L statements of Section
III-F are written for ANY K >= 2 phase slots and ANY device numbering, but the
simulation evidence is K = mcg_ctu_slots = 4 on the period universe {1,2,5}.
A reviewer will ask whether the constructive guarantees survive other slot
counts, other period universes, adversarial numbering families beyond the
residue ordering, and adversarial censuses.  R184 is a simulation-free
STRUCTURAL gate over that parameter space: it re-uses the production
implementations (balance4 = index mod K, balance_class = in-class rank mod K,
_dual_balanced_slots / DBP) and asserts the F1/F2 bounds by direct counting.

Grid (each cell = one (k, universe, census shape, ordering, draw) population):
  k          in {2,3,4,5,6,8,16,32}
  universe   in {1,2} x {1,2,5} (reference) x {2,5} x {2,5,11} x {1,2,5,11,20}
  shape      uniform / real_heavy (only universe {1,2,5}, probs 0.3/0.6/0.1)
             / dominant (80% in one class) / residual-adversarial
             (per-class n_c = q*k + r_c with r_c drawn toward k-1)
  ordering   random / grouped (class-contiguous) / residue (class packed onto
             the fewest mod-K residues; adversarial for balance4)
             / blocked (per-class full rounds then residual, adversarial
             residual alignment)
  draws      10 per (k, universe, shape, ordering), N random in 1..40000

Membership-change stream (churn): for 20 sampled censuses on the reference
universe (k = 4 and k = 8), apply 300 random join/leave ops each and assert
the recomputed DBP table satisfies F1 AND F2 after EVERY op.

Assertions (counted from the slot vectors, independent of the constructors):
  A1  DBP total per-slot maxdev <= 1 AND per-class per-slot maxdev <= 1
      (F1 AND F2 simultaneously) on every cell.
  A2  DBP total load vector attains the pigeonhole bound: min = floor(N/K),
      max = ceil(N/K), sum = N (capacity-optimal load in the balancing layer).
  A3  contrast rows (report, with existence assertions per k):
      balance4 total maxdev <= 1 always (F1 identity) while per-class maxdev
      >= 2 exists per k (F2 fails under residue/blocked numbering);
      balance_class per-class maxdev <= 1 always (F2) while total maxdev >= 2
      exists per k (F1 in the weak sense only).
  A4  churn: after every one of 6000 membership ops (20 x 300), the recomputed
      DBP table satisfies F1 AND F2 (the gNB O(P) re-rank claim, Section
      III-F / VII).

PREREGISTERED VERDICTS:
  V1  A1 holds on 100% of cells (worst DBP total maxdev == 1, per-class == 1).
  V2  A2 holds on 100% of cells.
  V3  A3 existence holds for every k in the grid (both contrast directions).
  V4  A4 holds on 100% of membership ops.

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json.  Read-only probe; no
production code is touched (the K/class-order parameters added to
_dual_balanced_slots in R184 default to the R182e behaviour bitwise).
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
import random
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

import numpy as np  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r170 = _load_tool("perturb_load_phase_control", "perturb_load_phase_control.py")
_dual = _r170._dual_balanced_slots

KS = (2, 3, 4, 5, 6, 8, 16, 32)
UNIVERSES = ((1, 2), (1, 2, 5), (2, 5), (2, 5, 11), (1, 2, 5, 11, 20))
ORDERINGS = ("random", "grouped", "residue", "blocked")
REAL_PROBS = {1: 0.3, 2: 0.6, 5: 0.1}
DRAWS = 10
N_MAX = 40000


def _census(rng: "np.random.RandomState", n: int, universe: tuple,
            shape: str, k: int) -> "np.ndarray":
    u = np.asarray(list(universe), dtype=int)
    if shape == "uniform":
        return rng.choice(u, size=n)
    if shape == "real_heavy":
        p = np.array([REAL_PROBS[int(x)] for x in u], dtype=float)
        p /= p.sum()
        return rng.choice(u, size=n, p=p)
    if shape == "dominant":
        out = rng.choice(u[1:], size=n) if len(u) > 1 else rng.choice(u, size=n)
        n1 = int(0.8 * n)
        out[:n1] = u[0]
        rng.shuffle(out)
        return out
    # residual-adversarial: every class but the last carries n_c = q*k+(k-1)
    # (one slot short of a full round), so per-class residual devices pile on
    # the same first k-1 slots under balance_class / residue orderings.
    per = len(u)
    share = n // per
    counts = []
    rem = n
    for j in range(per - 1):
        n_c = (max(share, k) // k) * k + (k - 1)
        n_c = int(min(n_c, rem))
        counts.append(int(n_c))
        rem -= int(n_c)
    counts.append(int(rem))
    out = []
    for p, c in zip(u, counts):
        out.extend([int(p)] * int(c))
    a = np.asarray(out, dtype=int)
    rng.shuffle(a)
    return a


def _order(periods: "np.ndarray", k: int, universe: tuple,
           kind: str) -> "np.ndarray":
    n = int(periods.size)
    if kind == "random":
        return periods
    if kind == "grouped":
        return np.sort(periods)
    counts = {int(p): int((periods == p).sum()) for p in universe}
    classes = sorted(counts, key=lambda p: -counts[p])
    if kind == "blocked":
        # per-class full rounds then residuals: residuals align on the same
        # residues across classes (adversarial residual alignment).
        out = []
        for p in classes:
            out.extend([int(p)] * counts[p])
        return np.asarray(out, dtype=int)
    # residue: fill_seq visits mod-K residue pools in ascending order; each
    # class is packed onto the fewest pools (adversarial for balance4).
    fill_seq = [i for r in range(k) for i in range(r, n, k)]
    assert len(fill_seq) == n
    ordered = []
    for p in classes:
        ordered.extend([int(p)] * counts[p])
    out = np.empty(n, dtype=int)
    for i, p in zip(fill_seq, ordered):
        out[i] = p
    return out


def _balance_class_slots(periods: "np.ndarray", k: int) -> "np.ndarray":
    n = int(periods.size)
    out = np.empty(n, dtype=int)
    rank = {}
    for i in range(n):
        p = int(periods[i])
        r = rank.get(p, 0)
        rank[p] = r + 1
        out[i] = int(r % k)
    return out


def _counts(periods: "np.ndarray", slots: "np.ndarray", k: int,
            universe: tuple) -> dict:
    total = np.bincount(slots, minlength=k)
    per = {}
    for p in universe:
        m = periods == int(p)
        if m.any():
            per[int(p)] = np.bincount(slots[m], minlength=k)
    return {"total": total, "per": per}


def _bounds(periods: "np.ndarray", counts: dict, k: int) -> dict:
    n = int(periods.size)
    t = counts["total"]
    t_floor = n // k
    t_ceil = -(-n // k)
    total_ok = bool(int(t.min()) == t_floor and int(t.max()) == t_ceil
                    and int(t.sum()) == n)
    per_ok = True
    per_worst = 0
    for p, v in counts["per"].items():
        n_c = int((periods == int(p)).sum())
        f = n_c // k
        c = -(-n_c // k)
        if int(v.min()) != f or int(v.max()) != c:
            per_ok = False
        per_worst = max(per_worst, int(v.max()) - int(v.min()))
    return {"total_maxdev": int(t.max()) - int(t.min()),
            "total_ok": bool(total_ok), "per_worst": int(per_worst),
            "per_ok": bool(per_ok)}


def _maxdev(v: "np.ndarray") -> int:
    return int(v.max()) - int(v.min()) if v.size else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ks = (2, 4, 32) if args.smoke else KS
    universes = ((1, 2, 5),) if args.smoke else UNIVERSES
    orderings = ("random", "residue") if args.smoke else ORDERINGS
    shapes = ("uniform", "real_heavy", "dominant", "residual_adversarial")
    draws = 2 if args.smoke else DRAWS
    rng = np.random.RandomState(184)

    t_all = time.time()
    cells = []
    worst = {"dbp_total": 0, "dbp_per": 0, "b4_per": 0, "bc_total": 0}
    for k in ks:
        for universe in universes:
            for shape in shapes:
                if shape == "real_heavy" and universe != (1, 2, 5):
                    continue
                for ordering in orderings:
                    for d in range(draws):
                        n = int(rng.randint(1, N_MAX))
                        raw = _census(rng, n, universe, shape, k)
                        periods = _order(raw, k, universe, ordering)
                        dbp = _dual(periods, k, universe=universe,
                                    class_order="asc")
                        b4 = np.arange(n) % k
                        bc = _balance_class_slots(periods, k)
                        c_d = _counts(periods, dbp, k, universe)
                        c_b4 = _counts(periods, b4, k, universe)
                        c_bc = _counts(periods, bc, k, universe)
                        b_d = _bounds(periods, c_d, k)
                        worst["dbp_total"] = max(worst["dbp_total"],
                                                 b_d["total_maxdev"])
                        worst["dbp_per"] = max(worst["dbp_per"], b_d["per_worst"])
                        b4_per_worst = max(
                            (_maxdev(c_b4["per"][p]) for p in c_b4["per"]),
                            default=0)
                        bc_total_worst = _maxdev(c_bc["total"])
                        worst["b4_per"] = max(worst["b4_per"], b4_per_worst)
                        worst["bc_total"] = max(worst["bc_total"],
                                                bc_total_worst)
                        cells.append({
                            "k": k, "universe": list(universe),
                            "shape": shape, "ordering": ordering,
                            "draw": d, "N": n,
                            "dbp_total_maxdev": b_d["total_maxdev"],
                            "dbp_per_worst": b_d["per_worst"],
                            "dbp_pigeonhole": b_d["total_ok"],
                            "dbp_F1F2": bool(b_d["total_ok"]
                                             and b_d["per_ok"]),
                            "b4_per_worst": b4_per_worst,
                            "bc_total_worst": bc_total_worst,
                        })

    # membership-change (churn) stream on the reference universe
    churn = []
    for k in (4, 8):
        for seq in range(10 if not args.smoke else 1):
            u = (1, 2, 5)
            base = _order(_census(rng, 3000, u, "real_heavy", k), k, u,
                          "residue")
            pops = base.tolist()
            ok = True
            first_bad = None
            for op in range(300):
                if pops and rng.rand() < 0.5:
                    pops.pop(int(rng.randint(0, len(pops))))
                else:
                    pops.append(int(rng.choice(u)))
                a = np.asarray(pops, dtype=int)
                dbp = _dual(a, k, universe=u)
                b = _bounds(a, _counts(a, dbp, k, u), k)
                if not (b["total_ok"] and b["per_ok"]):
                    ok = False
                    if first_bad is None:
                        first_bad = op
                    break
            churn.append({"k": k, "seq": seq, "ops_ok": 300 if ok
                          else first_bad, "pass": bool(ok)})

    # class-processing-order independence of the greedy (desc sweep)
    desc_cells = []
    for k in ks:
        for universe in universes:
            for ordering in ("random", "residue", "blocked"):
                for d in range(3):
                    n = 5000
                    raw = _census(rng, n, universe, "residual_adversarial", k)
                    periods = _order(raw, k, universe, ordering)
                    dbp = _dual(periods, k, universe=universe,
                                class_order="desc")
                    b = _bounds(periods, _counts(periods, dbp, k, universe), k)
                    desc_cells.append({"k": k, "universe": list(universe),
                                       "ordering": ordering, "draw": d,
                                       "F1F2": bool(b["total_ok"]
                                                    and b["per_ok"])})

    n_cells = len(cells)
    ok_F1F2 = all(c["dbp_F1F2"] for c in cells)
    ok_pigeon = all(c["dbp_pigeonhole"] for c in cells)
    ok_churn = all(c["pass"] for c in churn)
    ok_desc = all(c["F1F2"] for c in desc_cells)
    b4_contrast = {}
    bc_contrast = {}
    for k in ks:
        cells_k = [c for c in cells if c["k"] == k]
        b4_contrast[k] = {"worst": max((c["b4_per_worst"] for c in cells_k),
                                       default=0),
                          "exists_ge2": any(c["b4_per_worst"] >= 2
                                            for c in cells_k)}
        bc_contrast[k] = {"worst": max((c["bc_total_worst"] for c in cells_k),
                                       default=0),
                          "exists_ge2": any(c["bc_total_worst"] >= 2
                                            for c in cells_k)}

    gates = {
        "V1_dbp_F1F2_all_cells": bool(ok_F1F2),
        "V2_dbp_pigeonhole_all_cells": bool(ok_pigeon),
        "V3_b4_contrast_exists_per_k": all(v["exists_ge2"]
                                           for v in b4_contrast.values()),
        "V3_bc_contrast_exists_per_k": all(v["exists_ge2"]
                                           for v in bc_contrast.values()),
        "V4_churn_all_ops": bool(ok_churn),
        "V5_desc_order_F1F2_all_cells": bool(ok_desc),
    }
    out = {
        "protocol": {
            "probe": "R184 K/period-universe/census/numbering generalization "
                     "structure gate (simulation-free)",
            "k": list(ks), "universes": [list(u) for u in universes],
            "orderings": list(orderings), "draws": draws,
            "churn_ops": 300 * (20 if not args.smoke else 2),
            "generator": "_dual_balanced_slots (production helper, default "
                         "path bitwise = R182e)",
        },
        "cells": cells,
        "worst": worst,
        "churn": churn,
        "desc_cells": desc_cells,
        "contrast": {"b4_per": b4_contrast, "bc_total": bc_contrast},
        "gates": gates,
        "n_cells": n_cells,
        "wall_total_s": round(time.time() - t_all, 1),
        "generated": datetime.utcnow().isoformat(timespec="seconds"),
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_ksweep_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"R184 wrote {out_path} ({n_cells} cells, "
          f"wall {out['wall_total_s']}s)")
    print("R184 gates:", gates, "worst:", worst)
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
