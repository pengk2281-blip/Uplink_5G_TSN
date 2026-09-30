"""R206 (2026-09-14): PAP gap envelope -- simulation-free structural counting.

Theory: docs/design/legacy_5g/Q1_theoretical_foundations.md Sec. 1.5 (PAP formalisation,
Theorem 1 hardness, Proposition P10 production-domain optimality).

Definitions.  All census / ordering / slot constructors are reused verbatim
from the R184 instrument (extensions/legacy_5g/tools/perturb_arrival_balance_ksweep_gate.py) so
that the cells are the same populations R184 already covers.

  F(M)   = M (1 - exp(-(M-1)/N_CTU))          load-weighted collision functional
  F''(M) = (1/N_CTU) exp(-(M-1)/N_CTU) (2 - M/N_CTU)
           F''(M) > 0  <=>  M < 2 N_CTU       (rev23 / registered R194)

  L(t)    = #{devices : period | t}      per-frame load; fixed by period
                                         arithmetic under the aligned frame
                                         phase phi = 0 (P7), NOT a free variable
  L(t,k)                                 per-slot load: the ONLY free variable
                                         once phi is locked
  C_real  = sum_t sum_k F(L(t,k))        realised cost
  C_jen   = sum_t K F(L(t) / K)          Jensen value (P0)
  g       = (C_real - C_jen) / C_jen     relative gap

  C_jen is the EXACT optimum iff the K per-slot loads coincide on every frame,
  which holds by construction whenever K | n_p for every period class p
  (P2/P3 rank-mod-K places exactly n_p/K devices of class p in every slot).

  Taylor envelope (worst frame), from F convex + |dev| <= Delta = C(1-1/K)
  with C = |period universe| (P7):
      g  <=  (1/2) Delta^2 F''(Mbar) / F(Mbar),   Mbar = L(t)/K.

!!! SCOPE WARNING (made an explicit output, not an assumption) !!!
The Jensen step is a LOWER bound only while F is convex, i.e. while every
per-slot load stays below the ceiling 2 N_CTU = 32.  Past that ceiling F is
concave: K F(L/K) becomes an UPPER bound and "balancing minimises collisions"
no longer follows from convexity.  The R184 census grid runs N up to 40000,
i.e. per-slot loads far above the ceiling, so this script reports
  * inside_convex_window  -- whether every frame satisfies Mbar < 2 N_CTU,
  * max_mbar              -- the largest per-slot load in the cell,
for every cell, and ARM B locates the boundary by scanning the population.

ARM A  operating envelope: production universe {1,2,5}, censuses scaled so
       the peak per-slot load sits inside the convex window; reports the
       realised gap for ABP (balance_class) and DBP, plus the exact fraction.
ARM A2 exact cells: censuses with K | n_p for every class -- the gap must be
       exactly zero (this is the K | n_p branch of Proposition P10).
ARM B  convex-window boundary scan: sweep the population upward and report
       (max_mbar, g, sign) to expose where the second-order argument turns.

Evidence: artifacts/legacy_5g/logs/pap_gap_envelope.json + artifacts/legacy_5g/logs/pap_gap_envelope.md.  Read-only.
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
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
N_CTU = 16
CONVEX_CEIL = 2.0 * N_CTU          # F'' = 0 exactly here
EXACT_TOL = 1e-9                   # "gap is zero" tolerance for the K|n_p arm


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_ks = _load_tool("perturb_arrival_balance_ksweep_gate",
                 "perturb_arrival_balance_ksweep_gate.py")
_census = _ks._census
_order = _ks._order
_balance_class = _ks._balance_class_slots
_dual = _ks._dual

KS = _ks.KS
UNIVERSES = _ks.UNIVERSES
ORDERINGS = _ks.ORDERINGS
SHAPES = ("uniform", "real_heavy", "dominant", "residual_adversarial")
PROD_UNIVERSE = (1, 2, 5)


def F(m: float) -> float:
    """Load-weighted collision functional; F(0) = F(1) = 0."""
    if m <= 0:
        return 0.0
    return float(m) * (1.0 - math.exp(-(float(m) - 1.0) / N_CTU))


def Fpp(m: float) -> float:
    """F''; positive below the ceiling 2*N_CTU, zero at it, negative past it."""
    return ((1.0 / N_CTU) * math.exp(-(float(m) - 1.0) / N_CTU)
            * (2.0 - float(m) / N_CTU))


def hyperperiod(universe) -> int:
    h = 1
    for p in universe:
        h = h * int(p) // math.gcd(h, int(p))
    return h


def frame_loads(periods: np.ndarray, slots: np.ndarray, k: int,
                hyper: int) -> list:
    """Per-frame per-slot load vectors over [0, hyper)."""
    out = []
    for t in range(hyper):
        act = (t % periods) == 0
        if act.any():
            out.append(np.bincount(slots[act], minlength=k).astype(int))
        else:
            out.append(np.zeros(k, dtype=int))
    return out


def _cost(loads) -> float:
    return float(sum(F(v) for row in loads for v in row))


def _jensen(loads, k: int) -> float:
    tot = 0.0
    for row in loads:
        L = int(row.sum())
        if L > 0:
            tot += k * F(L / float(k))
    return tot


def _taylor(loads, k: int, C: int):
    """Worst-frame (1/2)Delta^2 F''/F plus convex-window diagnostics."""
    delta = C * (1.0 - 1.0 / float(k))
    worst = 0.0
    inside = True
    max_mbar = 0.0
    for row in loads:
        L = int(row.sum())
        if L <= 0:
            continue
        mbar = L / float(k)
        max_mbar = max(max_mbar, mbar)
        if mbar >= CONVEX_CEIL:
            inside = False
        f = F(mbar)
        if f > 0.0:
            cand = 0.5 * delta * delta * Fpp(mbar) / f
            worst = max(worst, cand)
    return worst, inside, max_mbar


def _cell(periods: np.ndarray, slots: np.ndarray, k: int, hyper: int,
          C: int, exact_expected: bool = False) -> dict:
    loads = frame_loads(periods, slots, k, hyper)
    real = _cost(loads)
    jen = _jensen(loads, k)
    gap = (real - jen) / jen if jen > 0.0 else 0.0
    bound, inside, max_mbar = _taylor(loads, k, C)
    cls = np.unique(periods)
    exact = bool(all(int((periods == p).sum()) % k == 0 for p in cls))
    rec = {
        "gap": gap, "real": real, "jensen": jen, "taylor_bound": bound,
        "inside_convex_window": bool(inside), "max_mbar": max_mbar,
        "exact_by_construction": exact,
    }
    if exact_expected:
        rec["exact_zero_gap_ok"] = bool(abs(gap) <= EXACT_TOL)
    return rec


def _agg(rows, key="gap"):
    v = [r[key] for r in rows]
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=float)
    return {
        "n": int(a.size),
        "max": float(a.max()),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "all_inside_window": bool(all(r["inside_convex_window"] for r in rows)),
        "violations_of_bound": int(sum(
            1 for r in rows if r["gap"] > r["taylor_bound"] + 1e-9)),
    }


def arm_a(smoke: bool) -> dict:
    """Operating envelope on the production universe, inside the window.

    Census sizes are scaled per K so the peak frame (t=0, all classes active)
    keeps Mbar = N/K well inside 2*N_CTU.
    """
    rng = np.random.RandomState(206)
    ks = (4, 8) if smoke else KS
    rows_abp, rows_dbp = [], []
    cells = []
    for k in ks:
        for shape in SHAPES:
            for ordering in ORDERINGS:
                for scale in (8, 16):
                    n = scale * k
                    raw = _census(rng, n, PROD_UNIVERSE, shape, k)
                    periods = _order(raw, k, PROD_UNIVERSE, ordering)
                    hyper = hyperperiod(PROD_UNIVERSE)
                    C = len(PROD_UNIVERSE)
                    for name, slots in (
                        ("abp_balance_class", _balance_class(periods, k)),
                        ("dbp_dual_balanced",
                         _dual(periods, k, universe=list(PROD_UNIVERSE),
                               class_order="asc")),
                    ):
                        rec = _cell(periods, slots, k, hyper, C)
                        rec.update({"k": int(k), "shape": shape,
                                    "ordering": ordering, "n": int(n),
                                    "arm": name})
                        cells.append(rec)
                        (rows_abp if name.startswith("abp") else rows_dbp).append(rec)
    return {
        "cells": cells,
        "summary": {
            "abp_balance_class": _agg(rows_abp),
            "dbp_dual_balanced": _agg(rows_dbp),
        },
    }


def arm_a2_exact(smoke: bool) -> dict:
    """Censuses with K | n_p for every class: the gap must be exactly zero."""
    rng = np.random.RandomState(2061)
    ks = (4, 8) if smoke else KS
    cells, ok = [], []
    for k in ks:
        for _ in range(6):
            # every class count a multiple of K (so K | n_p for all p)
            mult = {p: int(rng.randint(1, 6)) for p in PROD_UNIVERSE}
            out = []
            for p in PROD_UNIVERSE:
                out.extend([int(p)] * (mult[p] * k))
            raw = np.asarray(out, dtype=int)
            rng.shuffle(raw)
            periods = raw
            hyper = hyperperiod(PROD_UNIVERSE)
            for name, slots in (
                ("abp_balance_class", _balance_class(periods, k)),
                ("dbp_dual_balanced",
                 _dual(periods, k, universe=list(PROD_UNIVERSE),
                       class_order="asc")),
            ):
                rec = _cell(periods, slots, k, hyper, len(PROD_UNIVERSE),
                            exact_expected=True)
                rec.update({"k": int(k), "arm": name,
                            "class_counts": {str(p): mult[p] * k
                                             for p in PROD_UNIVERSE}})
                cells.append(rec)
                ok.append(rec["exact_zero_gap_ok"])
    return {"cells": cells,
            "all_zero_gap": bool(all(ok)),
            "n_cells": len(cells),
            "n_zero_gap": int(sum(ok))}


def arm_b(smoke: bool) -> dict:
    """Convex-window boundary scan: sweep the population upward at fixed census."""
    ks = (4,) if smoke else (2, 4, 8, 16, 32)
    ns = (32, 64, 96, 128, 192, 256, 384, 512, 1024, 4096)
    rows = []
    for k in ks:
        # class counts deliberately NOT multiples of K (2k-1 / 4k+1 / k+1),
        # otherwise the split is exact and the gap is identically zero by
        # construction -- useless for locating the convex-window boundary.
        base = np.asarray([1] * (2 * k - 1) + [2] * (4 * k + 1) + [5] * (k + 1),
                          dtype=int)
        for n in ns:
            reps = max(1, n // base.size)
            periods = np.tile(base, reps)
            if periods.size > 20000:
                continue
            hyper = hyperperiod(PROD_UNIVERSE)
            slots = _balance_class(periods, k)
            rec = _cell(periods, slots, k, hyper, len(PROD_UNIVERSE))
            rec.update({"k": int(k), "n": int(periods.size)})
            rows.append(rec)
    return {"cells": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    a = arm_a(args.smoke)
    a2 = arm_a2_exact(args.smoke)
    b = arm_b(args.smoke)

    out = {
        "protocol": {
            "probe": "R206 PAP gap envelope (simulation-free structural count)",
            "n_ctu": N_CTU,
            "convex_ceiling_2n_ctu": CONVEX_CEIL,
            "production_universe": list(PROD_UNIVERSE),
            "metric": "relative gap (C_real - C_jensen)/C_jensen",
            "arm_a": "operating envelope, production universe, inside window",
            "arm_a2": "K | n_p for every class -> gap must be exactly 0",
            "arm_b": "population sweep locating the convex-window boundary",
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "arm_a_operating_envelope": {
            "summary": a["summary"],
            "cells": a["cells"],
        },
        "arm_a2_exact_cells": a2,
        "arm_b_boundary_scan": b,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "pap_gap_envelope.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    md = [
        "# R206 -- PAP gap envelope (simulation-free structural counting)",
        "",
        f"- N_CTU = {N_CTU}; convex window `Mbar < 2*N_CTU = {CONVEX_CEIL:g}` "
        "(F'' > 0), F'' = 0 exactly at the ceiling, F'' < 0 past it.",
        "- Production universe {1,2,5}; frame loads fixed by period "
        "arithmetic (P7), only the intra-frame slot split is free.",
        "",
        "## ARM A -- operating envelope (inside the convex window)",
        "",
        "| arm | n | max gap | median gap | all inside window | bound violations |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in a["summary"].items():
        if s.get("n"):
            md.append(f"| {name} | {s['n']} | {s['max']:.3e} | "
                      f"{s['median']:.3e} | {s['all_inside_window']} | "
                      f"{s['violations_of_bound']} |")
    md += [
        "",
        "## ARM A2 -- exact cells (K | n_p for every class)",
        "",
        f"- cells: {a2['n_cells']}, gap exactly zero: {a2['n_zero_gap']}, "
        f"all zero: **{a2['all_zero_gap']}**",
        "",
        "## ARM B -- convex-window boundary scan",
        "",
        "| K | N | max Mbar | gap | inside window |",
        "|---|---|---|---|---|",
    ]
    for r in b["cells"]:
        md.append(f"| {r['k']} | {r['n']} | {r['max_mbar']:.1f} | "
                  f"{r['gap']:+.3e} | {r['inside_convex_window']} |")
    md += ["", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "pap_gap_envelope.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps(a["summary"], indent=1))
    print("ARM A2 all_zero_gap:", a2["all_zero_gap"],
          f"({a2['n_zero_gap']}/{a2['n_cells']})")
    print(f"saved artifacts/legacy_5g/logs/pap_gap_envelope.json + .md  "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
