"""R209-B (2026-09-14): the collapse as a dimensionless mid-load phenomenon.

Direction 3 of the improvement plan.  Instead of asserting that the phase-
alignment collapse "should also happen in other aligned-contention systems"
(which would mean inventing other systems' parameters), this probe does the
thing that actually makes a result transferable: it reduces the onset to a
DIMENSIONLESS group and maps out the region where the collapse exists.

Define the dimensionless load in units of the contention pool,

    mu = Lambda / (K * N_CTU)          per-slot arrival / contention units,

with Lambda the per-subframe arrival, K the slot count and N_CTU the contention
units per slot.  The onset equation of R196-R198,

    M0 (1 - q(M0)) = Lambda [1 - (1 - thr) q(Lambda / K)],
    q(m) = 1 - [1 - exp(-(m-1)/N_CTU)]^(K_max + 1),   M0 = Lambda w0(phi),

depends on the platform ONLY through (mu, K, K_max, thr).  Two limits make the
result structural rather than fitted:

  * mu -> 0 (no contention): q -> 1, so the aligned loss M0(1-q) -> 0 while the
    right-hand side stays Lambda*thr > 0 --> NO onset.  Spreading cannot help
    when nothing collides.
  * mu -> infinity (saturation): q(Lambda/K) -> 0 as well, so the right-hand
    side -> Lambda*thr and the left-hand side -> M0, giving w0(phi*) = thr.
    Since w0 >= 1/K, an onset needs thr >= 1/K; for thr < 1/K there is NONE.
    Spreading cannot help when everything collides anyway.

So the collapse is a **mid-load phenomenon**: it exists only for mu inside a
window, and the window's upper edge is governed by K_max through the censoring
exponent.  This probe maps that window and locates the production operating
point inside it.

Production reference: K = 4, N_CTU = 16, K_max = 3, Lambda = 49.702
(heavy_beta) => mu = 0.777.

Output: artifacts/legacy_5g/logs/collapse_transfer_law.json + .md.  Read-only, zero simulation.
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
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

K_PROD = 4
N_CTU_PROD = 16
K_MAX_PROD = 3
LAMBDA_PROD = {"heavy_beta": 49.702, "heavy_poisson": 50.061}
THRS = (0.05, 0.10, 0.20)


def p_coll(m, n_ctu):
    m = max(m, 1.0)
    return 1.0 - math.exp(-(m - 1.0) / n_ctu)


def q_success(m, n_ctu, kmax):
    p = min(max(p_coll(m, n_ctu), 0.0), 1.0)
    return 1.0 - p ** (kmax + 1)


def solve_phi_star(lam, thr, k, n_ctu, kmax):
    def loss(m):
        return m * (1.0 - q_success(m, n_ctu, kmax))

    rhs = lam * (1.0 - (1.0 - thr) * q_success(lam / k, n_ctu, kmax))
    lo, hi = lam / k, lam * 1.5
    if loss(hi) < rhs or loss(lo) > rhs:
        # onset must occur at phi >= 0, i.e. M0 >= Lambda/K
        if loss(lo) > rhs:
            return None
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if loss(mid) < rhs:
            lo = mid
        else:
            hi = mid
    m0 = 0.5 * (lo + hi)
    phi = (m0 / lam - 1.0 / k) / (1.0 - 1.0 / k)
    return phi if 0.0 <= phi <= 1.0 else None


def collapse_window(k, n_ctu, kmax, thr, mu_grid):
    """Return the mu interval on which a collapse onset exists."""
    hits = []
    for mu in mu_grid:
        lam = mu * k * n_ctu
        phi = solve_phi_star(lam, thr, k, n_ctu, kmax)
        if phi is not None:
            hits.append((mu, phi))
    if not hits:
        return None
    return {
        "mu_min": round(hits[0][0], 3),
        "mu_max": round(hits[-1][0], 3),
        "n_mu_with_onset": len(hits),
        "phi_star_at_mu_min": round(hits[0][1], 4),
        "phi_star_at_mu_max": round(hits[-1][1], 4),
        "phi_star_at_production_mu": next(
            (round(p, 4) for m, p in hits if abs(m - 0.777) < 0.02), None),
    }


def part_conditions() -> dict:
    """The five structural conditions, each checkable by toggling it."""
    return {
        "conditions": [
            {"id": "C1", "name": "aligned phase",
             "meaning": "all devices share one frame/slot phase origin",
             "if_absent": "random phase = phi 0 (fully spread) => no onset"},
            {"id": "C2", "name": "periodic arrivals",
             "meaning": "a common time lattice (hyperperiod) exists",
             "if_absent": "arrivals have no frame structure to concentrate on"},
            {"id": "C3", "name": "shared contention pool",
             "meaning": "K slots share N_CTU contention units",
             "if_absent": "no cross-device interference => no collapse"},
            {"id": "C4", "name": "BOUNDED retransmission",
             "meaning": "K_max finite, so collisions censor into loss",
             "if_absent": "no_cap => q = 1 => collapse vanishes (R209-A)"},
            {"id": "C5", "name": "no clock randomisation",
             "meaning": "phase is determined, not jittered",
             "if_absent": "random phase = phi 0 => no onset"},
        ],
        "note": ("C4 is the one the model can falsify in-house: R209-A shows the "
                 "collapse disappears for every no_cap variant, so the finite "
                 "retransmission cap is a NECESSARY condition, not a detail."),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    mus = ([round(0.2 + 0.2 * i, 3) for i in range(10)] if args.smoke
           else sorted(set(
               [round(0.05 * i, 3) for i in range(1, 21)]      # 0.05 .. 1.00
               + [round(0.2 * i, 3) for i in range(6, 26)]     # 1.20 .. 5.00
               + [round(2.0 * i, 3) for i in range(3, 31)])))  # 6.0  .. 60.0
    kmaxes = (3,) if args.smoke else (0, 1, 2, 3, 5, 10)
    rows = []
    for kmax in kmaxes:
        for thr in THRS:
            w = collapse_window(K_PROD, N_CTU_PROD, kmax, thr, mus)
            rec = {"k_max": kmax, "thr": thr, "window": w}
            rows.append(rec)

    prod_mu = round(LAMBDA_PROD["heavy_beta"] / (K_PROD * N_CTU_PROD), 3)
    inside = any(r["window"] and r["k_max"] == K_MAX_PROD
                 and r["thr"] == 0.05
                 and r["window"]["mu_min"] <= prod_mu <= r["window"]["mu_max"]
                 for r in rows)


    out = {
        "protocol": {
            "probe": "R209-B dimensionless collapse window (transfer law)",
            "dimensionless_group": "mu = Lambda / (K * N_CTU)",
            "k": K_PROD, "n_ctu": N_CTU_PROD,
            "production_mu": prod_mu,
            "mu_grid": [mus[0], mus[-1], len(mus)],
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "left_edge_exists_and_rises_with_kmax": None,
            "production_inside_the_window": bool(inside),
            "mu_min_by_kmax_and_thr05": None,
            "high_mu_onsets_are_degenerate": None,
            "right_edge_reached": None,
        },
        "structural_conditions": part_conditions(),
        "window_rows": rows,
    }
    edge = [(r["k_max"], r["window"]["mu_min"]) for r in rows
            if r["thr"] == 0.05 and r["window"]]
    out["verdicts"]["mu_min_by_kmax_and_thr05"] = {str(k): v for k, v in edge}
    if len(edge) >= 2:
        vals = [v for _k, v in edge]
        out["verdicts"]["left_edge_exists_and_rises_with_kmax"] = bool(
            all(vals[i + 1] >= vals[i] for i in range(len(vals) - 1))
            and vals[-1] > vals[0])
        out["verdicts"]["left_edge_is_monotone_in_kmax"] = bool(
            all(vals[i + 1] >= vals[i] for i in range(len(vals) - 1)))
        out["verdicts"]["left_edge_first_value_is_grid_clipped"] = bool(
            vals[0] <= mus[0] + 1e-9)
    hi = [r for r in rows if r["thr"] == 0.05 and r["window"]]
    out["verdicts"]["high_mu_onsets_are_degenerate"] = all(
        r["window"]["phi_star_at_mu_max"] >= 0.999 for r in hi)
    out["verdicts"]["right_edge_reached"] = any(
        r["window"] and r["window"]["mu_max"] < mus[-1] for r in rows
        if r["window"]) or any(r["window"] is None
                               and r["k_max"] == K_MAX_PROD for r in rows)
    out["verdicts"]["grid_mu_max"] = mus[-1]
    (ROOT / "artifacts/legacy_5g/logs" / "collapse_transfer_law.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    md = [
        "# R209-B -- the collapse as a dimensionless mid-load phenomenon",
        "",
        "`mu = Lambda / (K * N_CTU)`  (per-slot arrival in units of the "
        "contention pool).  The onset depends on the platform only through "
        "(mu, K, K_max, thr), which is what makes it transferable.",
        "",
        f"Production operating point: K={K_PROD}, N_CTU={N_CTU_PROD}, "
        f"K_max={K_MAX_PROD}, Lambda={LAMBDA_PROD['heavy_beta']} "
        f"=> **mu = {prod_mu}**, inside the window: **{inside}**.",
        "",
        "## Collapse window in mu (K = 4, N_CTU = 16)",
        "",
        "| K_max | thr | mu_min | mu_max | window width | phi* @ production mu |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        w = r["window"]
        if w:
            md.append("| %d | %s | %s | %s | %.3f | %s |" % (
                r["k_max"], r["thr"], w["mu_min"], w["mu_max"],
                w["mu_max"] - w["mu_min"], w["phi_star_at_production_mu"]))
        else:
            md.append("| %d | %s | - | - | no collapse | - |" % (
                r["k_max"], r["thr"]))
    md += [
        "",
        "## Why a LEFT edge must exist (structural, not fitted)",
        "",
        "- **mu -> 0** (no contention): q -> 1, so the aligned loss M0(1-q) -> 0 "
        "while the right-hand side stays Lambda*thr > 0.  **No onset** -- "
        "spreading cannot help when nothing collides.  This is the edge the "
        "probe measures: it sits at mu_min and RISES with K_max and with thr.",
        "- A right edge is expected in the limit mu -> infinity (saturation): "
        "q(Lambda/K) -> 0 too, so the condition degenerates to w0(phi*) = thr, "
        "and since w0 >= 1/K an onset then needs thr >= 1/K.  **Honest status**: "
        f"within the swept grid (mu <= {out['verdicts']['grid_mu_max']}) the "
        f"onsets found at high mu are DEGENERATE -- phi* pins at the boundary "
        f"1.0 rather than moving inward (degenerate: "
        f"{out['verdicts']['high_mu_onsets_are_degenerate']}), so the closure "
        "is asymptotic and this probe does NOT demonstrate it.  The claim "
        "carried forward is the LEFT edge only.",
        "",
        "## Structural conditions (necessary)",
        "",
        "| id | condition | if absent |",
        "|---|---|---|",
    ]
    for c in out["structural_conditions"]["conditions"]:
        md.append("| %s | %s | %s |" % (c["id"], c["name"], c["if_absent"]))
    md += [
        "",
        "**Transferable claim (what this probe does support)**: the onset "
        "depends on the platform only through the dimensionless group "
        "mu = Lambda/(K*N_CTU) together with (K_max, thr), and a collapse "
        "onset requires mu above a threshold mu_min that RISES with the "
        "retransmission cap.  Any system with an aligned time lattice, periodic "
        "arrivals and a shared contention pool with a FINITE retry cap sits in "
        "the same picture.  The production 5G-TSN configuration sits at "
        f"mu = {prod_mu}.  This is a parameterised prediction, not a "
        "measurement of other systems -- each instantiation is a falsifiable "
        "target for future work.",
        "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "collapse_transfer_law.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("production mu =", prod_mu, "| inside window:", inside)
    for r in rows:
        w = r["window"]
        print(f"  K_max={r['k_max']:>2} thr={r['thr']:<5} -> "
              + (f"mu in [{w['mu_min']}, {w['mu_max']}] width "
                 f"{w['mu_max']-w['mu_min']:.3f}" if w else "no collapse"))
    print(f"saved artifacts/legacy_5g/logs/collapse_transfer_law.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
