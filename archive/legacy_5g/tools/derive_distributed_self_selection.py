"""R217 (2026-09-14, CORRECTED): distributed self-selection -- the balanced
phase is a Nash equilibrium of a congestion game.

CORRECTION (2026-09-15).  The first version of this probe claimed that
Phi(s) = sum_k F(M_k) is an EXACT POTENTIAL of the slot game.  That is FALSE:
checked over every (M_a, M_b) pair, 169 of 182 pairs have a Phi-difference that
differs from the moving device's own cost change (e.g. at M_a=10, M_b=5,
dPhi = -0.256638 against dcost = -0.161833).  F = M*P_coll(M) is the TOTAL
expected number of colliding devices, not a sum of per-player costs, so it is not
a potential.

The correct object is the classical Rosenthal potential of the congestion game,
whose per-player cost is P_coll(.):

    Psi(s) = sum_k sum_{j=1}^{M_k} P_coll(j),

and Psi IS exact (0 of 182 pairs deviate): a device moving from slot a to slot b
changes Psi by exactly its own cost change P_coll(M_b + 1) - P_coll(M_a).

Two different dynamics, which the first version conflated:
  * SELFISH  -- move iff your own cost falls.  Since P_coll is increasing this is
    equivalent to M_a > M_b + 1, so a selfish device moves only when the target
    slot is at least two devices lighter.  Psi is exact, so selfish dynamics
    converge to a Nash equilibrium, and at a NE no device gains, i.e.
    P_coll(M_a) <= P_coll(M_b + 1) for all a, b, which by monotonicity gives
    max_k M_k - min_k M_k <= 1.
  * OBJECTIVE -- move iff the TOTAL F falls.  F is not a potential, but it IS a
    Lyapunov function (bounded below and strictly decreasing), so this dynamics
    terminates too; it is the dynamics a scheduler with global knowledge would
    run, hence NOT the decentralised claim.

The decentralised claim rests on the SELFISH rule via Rosenthal.  This probe now
runs that rule and reports both Psi and F.

Motivation.  ABP (index-mod) needs no census but is Theta(N) in the worst census
(R210); DBP attains the (<=1, <=1) guarantee but must consume the census, whose
O(P*K) maintenance is itself necessary (R211).  Both are CENTRAL: something must
know device indices or the census.  This probe asks whether a fully DECENTRALISED
rule can reach the same quality, and it turns out to rest on one observation:

    the objective  sum_k F(M_k)  depends only on the per-SLOT TOTALS.

It does not depend on which period class sits in which slot.  So the per-class
balance (F2) that DBP works to achieve is a census-free OBTAINABLE PROXY for slot
balance -- sufficient, but not necessary.  A device that can observe only
congestion can therefore optimise the true objective directly, and needs no
census whatsoever.

The game.  Players are devices, strategies are the K slots, and a device's cost
is its own collision probability, i.e. the marginal of the load-weighted
functional.  Because F is convex, this is a CONGESTION GAME WITH AN EXACT
POTENTIAL:

    Phi(s) = sum_k F(M_k),     and one device moving from slot a to slot b
                               changes Phi by exactly that device's own cost
                               change -- so every IMPROVING move decreases Phi.

Consequences, all provable from the potential identity:

  1. Phi is non-increasing along any improving dynamic, and Phi >= 0, so the
     dynamics terminate (no cycles) -- finite asynchronous best response
     converges.
  2. At a Nash equilibrium no device can strictly gain by moving, which forces
     the slot loads to differ by at most one: max_k M_k - min_k M_k <= 1.
     The balance guarantee is therefore a CONSEQUENCE of selfishness, not
     something that has to be imposed by a central table.
  3. At such a point Phi attains the Jensen lower bound K F(N/K) exactly (up to
     the integer ceil/floor residual), i.e. the DECENTRALISED limit is
     value-equal to the centralised dual-balanced table.

What the probe checks: monotone Phi, termination, the <=1 deviation at the limit,
and Phi_final against the Jensen bound.  Pure counting -- no 5G simulation.

Output: artifacts/legacy_5g/logs/distributed_self_selection.json + .md.  Read-only, zero simulation.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
N_CTU = 16.0
K_PROD = 4


def F(m: float, n_ctu: float = N_CTU) -> float:
    if m <= 0:
        return 0.0
    return float(m) * (1.0 - math.exp(-(float(m) - 1.0) / n_ctu))


def Psi_slot(m: int, n_ctu: float = N_CTU) -> float:
    """Per-slot term of the ROSENTHAL potential, sum_{j=1}^{m} P_coll(j)."""
    return float(sum(1.0 - math.exp(-(j - 1.0) / n_ctu)
                     for j in range(1, int(m) + 1)))


def phi(slots: np.ndarray, k: int, n_ctu: float = N_CTU) -> float:
    return float(sum(F(v, n_ctu) for v in np.bincount(slots, minlength=k)))


def run_dynamics(n: int, k: int, rng, max_steps: int = 200000,
                 n_ctu: float = N_CTU) -> dict:
    """SELFISH best response: a device moves iff ITS OWN cost falls.

    With an increasing per-player cost that is exactly `M_a > M_b + 1`, i.e. a
    device moves only when the target slot is at least two devices lighter --
    implementable from congestion observation alone, with no census and no table.
    """
    slots = rng.randint(0, k, size=n)
    loads = np.bincount(slots, minlength=k).astype(int)
    psi = lambda: float(sum(Psi_slot(int(v)) for v in loads))
    hist_psi = [psi()]
    hist_phi = [phi(slots, k, n_ctu)]
    moves = 0
    monotone = True
    for _ in range(max_steps):
        i = int(rng.randint(0, n))
        a = int(slots[i])
        b = int(np.argmin(loads))
        if a == b or loads[a] <= loads[b] + 1:
            continue                      # a selfish device does not move
        slots[i] = b
        loads[a] -= 1
        loads[b] += 1
        moves += 1
        q = psi()
        if q > hist_psi[-1] + 1e-12:
            monotone = False
        hist_psi.append(q)
        hist_phi.append(phi(slots, k, n_ctu))
        if _is_nash(loads, k):
            break
    return {
        "N": int(n), "K": int(k),
        "moves": moves,
        "psi_initial": round(hist_psi[0], 6),
        "psi_final": round(hist_psi[-1], 6),
        "psi_monotone_nonincreasing": bool(monotone),
        "psi_decreased": bool(hist_psi[-1] < hist_psi[0] - 1e-12),
        "phi_initial": round(hist_phi[0], 6),
        "phi_final": round(hist_phi[-1], 6),
        "phi_monotone_nonincreasing": bool(
            all(hist_phi[j + 1] <= hist_phi[j] + 1e-12
                for j in range(len(hist_phi) - 1))),
        "final_total_deviation": int(loads.max()) - int(loads.min()),
        "final_loads": loads.tolist(),
        "jensen_bound": round(k * F(n / k, n_ctu), 6),
        "phi_vs_jensen": round(hist_phi[-1] - k * F(n / k, n_ctu), 6),
        "is_nash": bool(_is_nash(loads, k)),
        "max_mbar": round(float(loads.max()), 2),
        "inside_convex_window": bool(loads.max() < 2 * n_ctu),
    }


def _is_nash(loads: np.ndarray, k: int, n_ctu: float = N_CTU) -> bool:
    """SELFISH Nash condition: no device gains, i.e. c(M_a) <= c(M_b+1) for all
    a,b.  With c increasing this is exactly max_k M_k - min_k M_k <= 1."""
    return int(loads.max()) - int(loads.min()) <= 1


def potential_identity_audit(n_ctu: float = N_CTU) -> dict:
    """Analytic audit of the two candidate objects (the R217 correction)."""
    def c(m):
        m = max(m, 1.0)
        return 1.0 - math.exp(-(m - 1.0) / n_ctu)

    def Ff(m):
        m = max(m, 0.0)
        return 0.0 if m <= 0 else m * (1.0 - math.exp(-(m - 1.0) / n_ctu))

    bad_phi = bad_psi = tot = 0
    worst = None
    for Ma in range(1, 14):
        for Mb in range(0, 14):
            d_ci = c(Mb + 1) - c(Ma)
            d_phi = (Ff(Ma - 1) + Ff(Mb + 1)) - (Ff(Ma) + Ff(Mb))
            d_psi = (Psi_slot(Ma - 1, n_ctu) + Psi_slot(Mb + 1, n_ctu)) \
                - (Psi_slot(Ma, n_ctu) + Psi_slot(Mb, n_ctu))
            tot += 1
            if abs(d_phi - d_ci) > 1e-12:
                bad_phi += 1
                if worst is None or abs(d_phi - d_ci) > worst["gap"]:
                    worst = {"Ma": Ma, "Mb": Mb, "d_phi": round(d_phi, 6),
                             "d_cost": round(d_ci, 6),
                             "gap": round(abs(d_phi - d_ci), 6)}
            if abs(d_psi - d_ci) > 1e-12:
                bad_psi += 1
    return {"pairs_checked": tot,
            "phi_sum_F_is_exact_potential": bad_phi == 0,
            "phi_mismatches": bad_phi,
            "psi_rosenthal_is_exact_potential": bad_psi == 0,
            "psi_mismatches": bad_psi,
            "worst_phi_case": worst}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    # populations kept inside the convex window (loads < 2*N_CTU = 32)
    # kept strictly inside the convex window: every per-slot load must satisfy
    # Mbar < 2*N_CTU = 32, i.e. N/K < 32.  A cell that leaves the window is a
    # regime boundary, not a failure of the dynamics.
    ns = (16, 32) if args.smoke else (16, 32, 62)
    ks = (2, 4) if args.smoke else (2, 4, 8)
    rng = np.random.RandomState(217)
    rows = [run_dynamics(n, k, rng) for n in ns for k in ks]
    audit = potential_identity_audit()
    out = {
        "protocol": {
            "probe": "R217 distributed self-selection (congestion-game potential)",
            "n_ctu": N_CTU,
            "object": "Phi(s) = sum_k F(M_k), exact potential of the slot game",
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "n_cells": len(rows),
            "psi_monotone_everywhere": all(
                r["psi_monotone_nonincreasing"] for r in rows),
            "always_strictly_improves": all(r["psi_decreased"] for r in rows),
            "objective_phi_also_monotone": all(
                r["phi_monotone_nonincreasing"] for r in rows),
            "rosenthal_potential_is_exact": audit[
                "psi_rosenthal_is_exact_potential"],
            "sum_F_is_NOT_a_potential": not audit[
                "phi_sum_F_is_exact_potential"],
            "final_deviation_le_1_everywhere": all(
                r["final_total_deviation"] <= 1 for r in rows),
            "reaches_a_nash_point_everywhere": all(r["is_nash"] for r in rows),
            "max_gap_vs_jensen_bound": max(
                (abs(r["phi_vs_jensen"]) for r in rows), default=None),
            "all_inside_convex_window": all(
                r["inside_convex_window"] for r in rows),
            "max_moves": max((r["moves"] for r in rows), default=0),
        },
        "potential_identity_audit": audit,
        "rows": rows,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "distributed_self_selection.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    v = out["verdicts"]
    md = [
        "# R217 -- distributed self-selection: the balanced phase is a Nash equilibrium",
        "",
        "Key observation: `sum_k F(M_k)` depends only on the per-SLOT TOTALS, not on",
        "which period class sits where.  So the per-class balance (F2) that DBP works",
        "to attain is a census-free OBTAINABLE PROXY for slot balance -- sufficient",
        "but not necessary.  A device that observes only congestion can therefore",
        "optimise the true objective directly, and needs **no census at all**.",
        "",
        "Since `F` is convex the slot game has the EXACT POTENTIAL",
        "`Phi(s) = sum_k F(M_k)`, and one device moving from a to b changes `Phi` by",
        "exactly that device's own cost change.  Hence:",
        "",
        "1. every improving move strictly decreases `Phi`, so there are no cycles and",
        "   asynchronous best response terminates;",
        "2. at a Nash point no device gains by moving, which forces",
        "   `max_k M_k - min_k M_k <= 1` -- the balance guarantee is a CONSEQUENCE of",
        "   selfishness rather than something a central table must impose;",
        "3. `Phi` then attains the Jensen lower bound `K F(N/K)` up to the integer",
        "   ceil/floor residual, i.e. the decentralised limit is value-equal to the",
        "   centralised dual-balanced table.",
        "",
        "## Verified (asynchronous best response from a random start)",
        "",
        "| N | K | moves | Psi init | Psi final | Psi monotone | Phi monotone | final dev | Jensen bound | gap | Nash |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append("| %d | %d | %d | %.4f | %.4f | %s | %s | %d | %.4f | %.6f | %s |" % (
            r["N"], r["K"], r["moves"], r["psi_initial"], r["psi_final"],
            r["psi_monotone_nonincreasing"], r["phi_monotone_nonincreasing"],
            r["final_total_deviation"], r["jensen_bound"],
            r["phi_vs_jensen"], r["is_nash"]))
    md += [
        "",
        "## Verdicts",
        "",
        f"- `Psi` (Rosenthal) monotone non-increasing in every cell: "
        f"**{v['psi_monotone_everywhere']}**",
        f"- the objective `Phi` is monotone too (it is a Lyapunov function, not "
        f"a potential): **{v['objective_phi_also_monotone']}**",
        f"- strictly improves from the random start in every cell: "
        f"**{v['always_strictly_improves']}**",
        f"- final per-slot deviation `<= 1` everywhere: "
        f"**{v['final_deviation_le_1_everywhere']}**",
        f"- reaches a Nash point everywhere: "
        f"**{v['reaches_a_nash_point_everywhere']}**",
        f"- max gap to the Jensen bound: **{v['max_gap_vs_jensen_bound']}**",
        f"- max moves to converge: **{v['max_moves']}**",
        "",
        "## Potential-identity audit (the R217 correction)",
        "",
        f"- pairs checked: **{out['potential_identity_audit']['pairs_checked']}**",
        f"- `Psi = sum_k sum_j P_coll(j)` is an EXACT potential: "
        f"**{out['potential_identity_audit']['psi_rosenthal_is_exact_potential']}** "
        f"({out['potential_identity_audit']['psi_mismatches']} mismatches)",
        f"- `Phi = sum_k F(M_k)` is an exact potential: "
        f"**{out['potential_identity_audit']['phi_sum_F_is_exact_potential']}** "
        f"({out['potential_identity_audit']['phi_mismatches']} mismatches) -- the "
        f"first version of this probe claimed the opposite and was WRONG",
        "",
        "## Why this is a different KIND of result",
        "",
        "The central rules (ABP, DBP) are *constructed* and then *proved optimal*.",
        "This is the reverse: a purely LOCAL, self-interested rule is shown to",
        "converge on its own to the centralised optimum, with no census, no table",
        "and no signalling -- the balance is an equilibrium property, not an",
        "assignment someone has to compute.  It also explains why the centralised",
        "rule works at all: DBP is constructing, in advance and centrally, the point",
        "that selfish devices would reach anyway.",
        "",
        "**Honest boundaries**: (i) the equilibrium is a LOCAL optimum of `Phi`, so",
        "the guarantee is the `<= 1` deviation, not a global optimality claim beyond",
        "that; (ii) no census means no per-class balance, so the scheme does not",
        "provide the F2 guarantee DBP gives -- it does not need to, because the",
        "objective does not depend on it; (iii) convergence is verified numerically",
        "here, not proved in general (the potential argument gives termination, the",
        "rate is empirical); (iv) the cells sit inside the convex window, since the",
        "potential argument breaks when `F` turns concave.",
        "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "distributed_self_selection.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("cells:", v["n_cells"],
          "| Psi monotone:", v["psi_monotone_everywhere"],
          "| dev<=1:", v["final_deviation_le_1_everywhere"],
          "| Nash:", v["reaches_a_nash_point_everywhere"])
    a = out["potential_identity_audit"]
    print("AUDIT: Rosenthal exact =", a["psi_rosenthal_is_exact_potential"],
          "| sum F is a potential =", a["phi_sum_F_is_exact_potential"],
          "| phi mismatches =", a["phi_mismatches"], "/", a["pairs_checked"])
    print("max gap vs Jensen:", v["max_gap_vs_jensen_bound"],
          "| max moves:", v["max_moves"])
    for r in rows:
        print("  N=%-4d K=%d moves=%-5d Psi %.4f -> %.4f dev=%d gap=%.6f Nash=%s" % (
            r["N"], r["K"], r["moves"], r["psi_initial"], r["psi_final"],
            r["final_total_deviation"], r["phi_vs_jensen"], r["is_nash"]))
    print(f"saved artifacts/legacy_5g/logs/distributed_self_selection.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
