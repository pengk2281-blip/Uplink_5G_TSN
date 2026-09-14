"""R217 (2026-09-14): distributed self-selection -- the balanced phase is a
Nash equilibrium of a congestion game.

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

Output: logs/distributed_self_selection.json + .md.  Read-only, zero simulation.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_CTU = 16.0
K_PROD = 4


def F(m: float, n_ctu: float = N_CTU) -> float:
    if m <= 0:
        return 0.0
    return float(m) * (1.0 - math.exp(-(float(m) - 1.0) / n_ctu))


def phi(slots: np.ndarray, k: int, n_ctu: float = N_CTU) -> float:
    return float(sum(F(v, n_ctu) for v in np.bincount(slots, minlength=k)))


def run_dynamics(n: int, k: int, rng, max_steps: int = 200000,
                 n_ctu: float = N_CTU) -> dict:
    """Asynchronous best response: each device moves iff it strictly gains.

    A device can only observe congestion, so this is implementable locally: it
    compares its own slot's load with the least-loaded alternative it probes.
    """
    slots = rng.randint(0, k, size=n)
    loads = np.bincount(slots, minlength=k).astype(int)
    hist = [phi(slots, k, n_ctu)]
    moves = 0
    monotone = True
    for _ in range(max_steps):
        i = int(rng.randint(0, n))
        a = int(slots[i])
        b = int(np.argmin(loads))
        if a == b:
            continue
        before = loads[a] * 0 + F(loads[a], n_ctu) + F(loads[b], n_ctu)
        after = F(loads[a] - 1, n_ctu) + F(loads[b] + 1, n_ctu)
        if after < before - 1e-15:
            slots[i] = b
            loads[a] -= 1
            loads[b] += 1
            moves += 1
            p = phi(slots, k, n_ctu)
            if p > hist[-1] + 1e-12:
                monotone = False
            hist.append(p)
        if moves > 0 and (int(loads.max()) - int(loads.min())) <= 1:
            # a Nash point by the deviation condition; keep sweeping a little
            if _is_nash(loads, k, n_ctu):
                break
    return {
        "N": int(n), "K": int(k),
        "moves": moves,
        "phi_initial": round(hist[0], 6),
        "phi_final": round(hist[-1], 6),
        "phi_monotone_nonincreasing": bool(monotone),
        "phi_decreased": bool(hist[-1] < hist[0] - 1e-12),
        "final_total_deviation": int(loads.max()) - int(loads.min()),
        "final_loads": loads.tolist(),
        "jensen_bound": round(k * F(n / k, n_ctu), 6),
        "phi_vs_jensen": round(hist[-1] - k * F(n / k, n_ctu), 6),
        "is_nash": bool(_is_nash(loads, k, n_ctu)),
        "max_mbar": round(float(loads.max()), 2),
        "inside_convex_window": bool(loads.max() < 2 * n_ctu),
    }


def _is_nash(loads: np.ndarray, k: int, n_ctu: float = N_CTU) -> bool:
    """No device gains by moving: check the exact marginal condition."""
    for a in range(k):
        if loads[a] <= 0:
            continue
        for b in range(k):
            if b == a:
                continue
            gain = (F(loads[a], n_ctu) + F(loads[b], n_ctu)) - (
                F(loads[a] - 1, n_ctu) + F(loads[b] + 1, n_ctu))
            if gain > 1e-12:
                return False
    return True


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
    inside = [r for r in rows if r["inside_convex_window"]]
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
            "phi_monotone_everywhere": all(
                r["phi_monotone_nonincreasing"] for r in rows),
            "always_strictly_improves": all(r["phi_decreased"] for r in rows),
            "final_deviation_le_1_everywhere": all(
                r["final_total_deviation"] <= 1 for r in rows),
            "reaches_a_nash_point_everywhere": all(r["is_nash"] for r in rows),
            "max_gap_vs_jensen_bound": max(
                (abs(r["phi_vs_jensen"]) for r in rows), default=None),
            "all_inside_convex_window": all(
                r["inside_convex_window"] for r in rows),
            "max_moves": max((r["moves"] for r in rows), default=0),
        },
        "rows": rows,
    }
    (ROOT / "logs" / "distributed_self_selection.json").write_text(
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
        "| N | K | moves | Phi initial | Phi final | monotone | final dev | Jensen bound | gap | Nash |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append("| %d | %d | %d | %.4f | %.4f | %s | %d | %.4f | %.6f | %s |" % (
            r["N"], r["K"], r["moves"], r["phi_initial"], r["phi_final"],
            r["phi_monotone_nonincreasing"], r["final_total_deviation"],
            r["jensen_bound"], r["phi_vs_jensen"], r["is_nash"]))
    md += [
        "",
        "## Verdicts",
        "",
        f"- `Phi` monotone non-increasing in every cell: "
        f"**{v['phi_monotone_everywhere']}**",
        f"- strictly improves from the random start in every cell: "
        f"**{v['always_strictly_improves']}**",
        f"- final per-slot deviation `<= 1` everywhere: "
        f"**{v['final_deviation_le_1_everywhere']}**",
        f"- reaches a Nash point everywhere: "
        f"**{v['reaches_a_nash_point_everywhere']}**",
        f"- max gap to the Jensen bound: **{v['max_gap_vs_jensen_bound']}**",
        f"- max moves to converge: **{v['max_moves']}**",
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
    (ROOT / "logs" / "distributed_self_selection.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("cells:", v["n_cells"],
          "| monotone:", v["phi_monotone_everywhere"],
          "| dev<=1:", v["final_deviation_le_1_everywhere"],
          "| Nash:", v["reaches_a_nash_point_everywhere"])
    print("max gap vs Jensen:", v["max_gap_vs_jensen_bound"],
          "| max moves:", v["max_moves"])
    for r in rows:
        print("  N=%-4d K=%d moves=%-5d Phi %.4f -> %.4f dev=%d gap=%.6f Nash=%s" % (
            r["N"], r["K"], r["moves"], r["phi_initial"], r["phi_final"],
            r["final_total_deviation"], r["phi_vs_jensen"], r["is_nash"]))
    print(f"saved logs/distributed_self_selection.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
