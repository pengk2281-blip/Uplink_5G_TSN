"""R186: class-grouping skew -> forwarding-cost lower bound (rate domain).

Context (C2' mechanism claim, template B, Section III-F): the L capacity
lemma states that a slot with arrival load above its forwarding capacity is a
sufficient condition for bridge-side loss and that the balanced tables remove
it, but the SRp residual (P phi=0.75 -22.7%, pure-periodic family
-15.8%/-37.2%) is only quantified empirically.  A reviewer will ask whether
that residual is structural (a property of the class-grouped phase) or just a
measured accident.  R186 closes the gap by restating the comparison in the
RATE domain -- the physical quantity that reaches the TSN bridge -- and by
deriving, then counting, the class-grouping penalty:

  rate weights   w_c = n_c / p_c     (mean periodic arrivals per sf of class c)
  conservation   A   = sum_c w_c     (phase-independent, Section III-F)
  balanced mean  mu  = A / K
  class-grouped  a^sigma_s = sum_{c : sigma(c)=s} w_c   (whole classes on one
                 slot, the SRp phase sigma(p) = class rank, paper
                 SLOT_BY_PERIOD = {1:0, 2:1, 5:2})
  DBP rate load  a^dbp_s = sum_{i : slot_i = s} 1/p_i   (production
                 _dual_balanced_slots device-level table, rate view)
  capacity cost  D(t; m) = sum_s max(a^t_s - m*mu, 0)   (uniform slot capacity
                 C = m*mu, the L-lemma forwarding-capacity deficit; D = 0 for
                 every slot at or below capacity)

Structural claims (counted, no simulation):
  A1  conservation: sum_s a^sigma_s == sum_s a^dbp_s == A for every cell
      (the phase table moves arrivals, it does not create or destroy them).
  A2  single-class impulse: the class-grouped peak obeys
      max_s a^sigma_s >= max_c w_c, so any census with a class weight above
      the balanced mean (w_c > A/K) has a class-grouped peak above the
      balanced mean; the SRp mapping places the 60% p=2 class alone on slot
      1, so on the reproduced census the peak is ~1.9-2.2x mu while the
      all-on-slot-0 baseline is K x mu = 4x mu.
  A3  loss interval: whenever max_s a^dbp_s < m*mu <= max_s a^sigma_s (a
      non-empty capacity margin interval, uniform C = m*mu), the DBP table
      carries zero forwarding-capacity loss while the class-grouped table
      loses at least max_s a^sigma_s - m*mu per sf -- the SRp residual is a
      combinatorial consequence of the census, not a measured accident.
  A4  class grouping relieves but does not remove the skew: on every
      real-census cell 1 < max_s a^sigma_s / mu < K = max_s a^slot0_s / mu
      (SRp sits strictly between the aligned baseline and the balanced
      tables), matching the empirical ordering SRp < ABP/DBP ~ random.

Grid (each cell = one (k, universe, shape, draw) population):
  k         in {2,3,4,8,16} with k >= len(universe)
  universe  (1,2,5) reference / (1,2) / (2,5)
  shape     real_heavy (probs 0.3/0.6/0.1, universe {1,2,5} only)
            / uniform / dominant-80% (one class) / rate-dominant (80% in the
            highest-rate class p_min)
  draws     10 per (k, universe, shape), N uniform in 40..40000

PREREGISTERED VERDICTS:
  V1  A1 holds on 100% of cells (conservation, both tables).
  V2  A2 holds on 100% of cells with w_max > A/K, and on the real-census
      cells the class-grouped peak ratio lies in (1, K).
  V3  A3 holds on >= 99% of the real-census / dominant cells (a capacity
      margin interval [r_dbp, r_sigma] of positive length exists on the
      m-grid); reported as the per-cell r_dbp / r_sigma distribution.
  V4  A4 holds on 100% of the real-census cells (1 < r_sigma < K).

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_ratecost_gate.json.  Read-only probe;
no production code is touched (the DBP table is the production helper).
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


_dual = _load_tool("perturb_load_phase_control",
                   "perturb_load_phase_control.py")._dual_balanced_slots

UNIVERSES = ((1, 2, 5), (1, 2), (2, 5))
REAL_PROBS = {1: 0.3, 2: 0.6, 5: 0.1}
KS = (2, 3, 4, 8, 16)
N_MAX = 40000
DRAWS = 10
MS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


def _census(rng: "np.random.RandomState", n: int, universe: tuple,
            shape: str) -> "np.ndarray":
    u = np.asarray(list(universe), dtype=int)
    if shape == "real_heavy":
        p = np.array([REAL_PROBS[int(x)] for x in u], dtype=float)
        p /= p.sum()
        return rng.choice(u, size=n, p=p)
    if shape == "uniform":
        return rng.choice(u, size=n)
    if shape == "dominant":
        out = rng.choice(u[1:], size=n) if len(u) > 1 else rng.choice(u, size=n)
        n1 = int(0.8 * n)
        out[:n1] = u[0]
        rng.shuffle(out)
        return out
    # rate-dominant: 80% of devices in the highest-rate class (smallest p)
    hi = int(u.min())
    lo = u[u != hi]
    out = rng.choice(lo, size=n) if lo.size else rng.choice(u, size=n)
    n1 = int(0.8 * n)
    out[:n1] = hi
    rng.shuffle(out)
    return out


def _slot_loads(periods: "np.ndarray", slots: "np.ndarray", k: int) -> dict:
    """Per-slot mean periodic arrival rate (per sf) for a phase table."""
    rate = 1.0 / periods.astype(float)
    a = np.zeros(k, dtype=float)
    for s in range(k):
        m = slots == s
        if m.any():
            a[s] = float(rate[m].sum())
    return {"loads": a, "sum": float(a.sum())}


def _class_grouped_slots(periods: "np.ndarray", k: int,
                         universe: tuple) -> "np.ndarray":
    """SRp phase: every device of period class c sits on class slot
    sigma(c) = rank of c in universe (paper {1:0, 2:1, 5:2})."""
    sigma = {int(p): j for j, p in enumerate(universe)}
    return np.array([sigma[int(p)] for p in periods], dtype=int)


def _capacity_deficit(loads: "np.ndarray", cap: float) -> float:
    return float(np.maximum(loads - cap, 0.0).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ks = (2, 4) if args.smoke else KS
    universes = ((1, 2, 5),) if args.smoke else UNIVERSES
    draws = 2 if args.smoke else DRAWS
    rng = np.random.RandomState(186)

    t_all = time.time()
    cells = []
    real_cells = []   # shape == real_heavy on the reference universe
    n_conserv_bad = 0
    n_impulse_bad = 0
    n_peak_ratio_viol = 0
    for k in ks:
        for universe in universes:
            if k < len(universe):
                continue
            shapes = ("real_heavy",) if universe == (1, 2, 5) else \
                ("uniform", "dominant", "rate_dominant")
            if not args.smoke:
                shapes = ("real_heavy", "uniform", "dominant",
                          "rate_dominant") if universe == (1, 2, 5) else \
                    ("uniform", "dominant", "rate_dominant")
            for shape in shapes:
                for d in range(draws):
                    n = int(rng.randint(40, N_MAX))
                    periods = _census(rng, n, universe, shape)
                    sigma_slots = _class_grouped_slots(periods, k, universe)
                    dbp_slots = _dual(periods, k, universe=list(universe),
                                      class_order="asc")
                    a_sigma = _slot_loads(periods, sigma_slots, k)
                    a_dbp = _slot_loads(periods, dbp_slots, k)
                    a_slot0 = float((1.0 / periods.astype(float)).sum())
                    A = a_slot0
                    mu = A / k
                    r_sigma = float(a_sigma["loads"].max() / mu) if mu else 0.0
                    r_dbp = float(a_dbp["loads"].max() / mu) if mu else 0.0
                    r_slot0 = k if mu else 0.0
                    deficits = {
                        "m=%.2f" % m: {
                            "srp": round(_capacity_deficit(
                                a_sigma["loads"], m * mu), 6),
                            "dbp": round(_capacity_deficit(
                                a_dbp["loads"], m * mu), 6),
                        } for m in MS}
                    cons_ok = (abs(a_sigma["sum"] - A) < 1e-6
                               and abs(a_dbp["sum"] - A) < 1e-6)
                    if not cons_ok:
                        n_conserv_bad += 1
                    counts = {int(p): int((periods == int(p)).sum())
                              for p in universe}
                    w = {int(p): counts[int(p)] / int(p) for p in universe}
                    w_max = max(w.values())
                    impulse_ok = (w_max <= mu) or (r_sigma >= w_max / mu - 1e-9)
                    if w_max > mu and not impulse_ok:
                        n_impulse_bad += 1
                    peak_in_ok = (r_sigma > 1.0) and (r_sigma < r_slot0 + 1e-9)
                    if shape == "real_heavy" and universe == (1, 2, 5) \
                            and not peak_in_ok:
                        n_peak_ratio_viol += 1
                    # A3 loss interval: a capacity margin m* exists with the
                    # DBP table at zero forwarding-cost deficit while the
                    # class-grouped table still loses arrivals (r_dbp <= m*
                    # < r_sigma on the m-grid).
                    m_ok = all(
                        deficits["m=%.2f" % m]["dbp"] <=
                        deficits["m=%.2f" % m]["srp"] + 1e-9
                        for m in MS)
                    interval_ok = any(
                        deficits["m=%.2f" % m]["dbp"] == 0.0
                        and deficits["m=%.2f" % m]["srp"] > 0.0
                        for m in MS)
                    cell = {
                        "k": k, "universe": list(universe), "shape": shape,
                        "draw": d, "N": n,
                        "A": round(A, 4), "mu": round(mu, 4),
                        "srp_loads": [round(x, 4)
                                      for x in a_sigma["loads"].tolist()],
                        "dbp_loads": [round(x, 4)
                                      for x in a_dbp["loads"].tolist()],
                        "r_sigma": round(r_sigma, 4),
                        "r_dbp": round(r_dbp, 4),
                        "r_slot0": r_slot0,
                        "conservation_ok": bool(cons_ok),
                        "impulse_ok": bool(impulse_ok),
                        "deficit_ordered": bool(m_ok),
                        "loss_interval_exists": bool(interval_ok),
                        "deficits": deficits,
                        "w_share": {str(p): round(w[p] / A, 4)
                                    for p in universe},
                    }
                    cells.append(cell)
                    if shape == "real_heavy" and universe == (1, 2, 5):
                        real_cells.append(cell)

    n_cells = len(cells)
    n_real = len(real_cells)
    V1 = n_conserv_bad == 0
    V2 = n_impulse_bad == 0
    r_sigma_real = [c["r_sigma"] for c in real_cells]
    V4 = n_peak_ratio_viol == 0 and bool(real_cells) and \
        (min(r_sigma_real) > 1.0) and (max(r_sigma_real) < max(KS))
    ordered = [c for c in cells if c["deficit_ordered"]]
    interval_cells = [c for c in cells if c["loss_interval_exists"]]
    V3 = len(ordered) == n_cells and \
        len(interval_cells) >= int(0.99 * n_cells) and \
        (bool(real_cells) and all(c["r_sigma"] - c["r_dbp"] > 0.05
                                  for c in real_cells))

    gates = {
        "V1_conservation_all_cells": bool(V1),
        "V2_single_class_impulse_all_cells": bool(V2),
        "V3_loss_interval_real_census": bool(V3),
        "V4_peak_ratio_between_1_and_K_real": bool(V4),
    }
    real_k4 = [c for c in real_cells if c["k"] == 4]
    out = {
        "protocol": {
            "probe": "R186 class-grouping skew -> forwarding-cost lower "
                     "bound (rate domain, simulation-free structure gate)",
            "k": list(ks), "universes": [list(u) for u in universes],
            "draws": draws, "N_range": [40, N_MAX],
            "capacity_margins_m": list(MS),
            "phase_tables": {"srp_class_grouped": "whole class on class "
                             "slot (paper SLOT_BY_PERIOD 1/2/5 -> 0/1/2)",
                             "dbp": "production _dual_balanced_slots",
                             "slot0_all": "aligned baseline, all on slot 0"},
        },
        "summary": {
            "n_cells": n_cells, "n_real_census": n_real,
            "r_sigma_real_min": round(min(r_sigma_real), 4),
            "r_sigma_real_median": round(float(np.median(r_sigma_real)), 4),
            "r_sigma_real_max": round(max(r_sigma_real), 4),
            "r_dbp_real_max": round(max(c["r_dbp"] for c in real_cells), 4),
            "real_k4_peak_ratio": {
                "min": round(min(c["r_sigma"] for c in real_k4), 4),
                "median": round(float(np.median(
                    [c["r_sigma"] for c in real_k4])), 4),
                "max": round(max(c["r_sigma"] for c in real_k4), 4),
                "n": len(real_k4),
            },
        },
        "gates": gates,
        "n_conservation_bad": n_conserv_bad,
        "n_impulse_bad": n_impulse_bad,
        "n_peak_ratio_viol": n_peak_ratio_viol,
        "n_cells_deficit_ordered": len(ordered),
        "n_cells_loss_interval": len(interval_cells),
        "wall_total_s": round(time.time() - t_all, 1),
        "generated": datetime.utcnow().isoformat(timespec="seconds"),
    }
    out["cells"] = cells
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_ratecost_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"R186 wrote {out_path} ({n_cells} cells, wall "
          f"{out['wall_total_s']}s)")
    print("R186 gates:", gates, "summary:", out["summary"])
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
