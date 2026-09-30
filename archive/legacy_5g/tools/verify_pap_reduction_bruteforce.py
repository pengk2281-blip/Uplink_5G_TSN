"""R208 (2026-09-14): brute-force audit of the PAP hardness reduction.

Direction A, review gate G2 of docs/design/legacy_5g/Q1_theoretical_foundations.md Sec.1.5.7.
The reduction of Sec.1.5.2 asserts an EQUIVALENCE:

    PAP optimum == m * F(B)   <=>   the 3-PARTITION instance is solvable,

in BOTH constructions -- (a) K = 1, only the frame phases free; (b) phi = 0,
K = m, only the slot assignment free.  An equivalence claim is exactly the kind
of step that can be wrong in the direction nobody checks (the "<=" half is
usually easy, the "=>" half is where the convexity hypothesis does the work),
so this script does not restate it: it brute-forces every assignment on small
instances and checks the two-sided equivalence numerically, together with the
convex-window precondition and the "exactly three items per frame" consequence
of a_i in (B/4, B/2).

Instances (hand-built solvable / unsolvable pairs at the same m and B, so the
test cannot pass by accident of the instance being trivially balanced):

  m = 2, B = 100, items in (25, 50), sum = mB = 200
      solvable   : 33 33 34 33 33 34        -> {33,33,34} x2
      unsolvable : 31 31 31 31 31 45        -> the group holding 45 can only
                                              reach 107 or 93, never 100
  m = 3, B = 100, items in (25, 50), sum = mB = 300
      solvable   : 33 34 33 x3              -> {33,34,33} x3
      unsolvable : 33 x8 + 36               -> a group with 36 sums to 102/93,
                                              an all-33 group to 99, never 100

Output: artifacts/legacy_5g/logs/pap_reduction_bruteforce.json + .md.  Read-only, zero simulation.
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
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def F(m: float, n_ctu: float) -> float:
    """Load-weighted collision functional; F(0) = F(1) = 0."""
    if m <= 0:
        return 0.0
    return float(m) * (1.0 - math.exp(-(float(m) - 1.0) / n_ctu))


def three_partition_solvable(items, m: int, B: int) -> bool:
    """Independent brute-force check: m groups of exactly 3, each summing to B."""
    n = len(items)
    if n != 3 * m:
        return False
    idx = list(range(n))
    target = tuple([B] * m)
    for perm in itertools.permutations(idx):
        groups = [0] * m
        ok = True
        for g in range(m):
            s = sum(items[perm[3 * g + t]] for t in range(3))
            if s != B:
                ok = False
                break
            groups[g] = s
        if ok and tuple(groups) == target:
            return True
    return False


def pap_opt_frame_dim(items, m: int, n_ctu: float) -> float:
    """(a) K = 1, only frame phases free.  T = lcm = m; each flow active once."""
    n = len(items)
    best = float("inf")
    for phi in itertools.product(range(m), repeat=n):
        loads = [0.0] * m
        for i, t in enumerate(phi):
            loads[t] += items[i]
        cost = sum(F(L, n_ctu) for L in loads)
        best = min(best, cost)
    return best


def pap_opt_slot_dim(items, m: int, n_ctu: float) -> float:
    """(b) phi = 0, K = m; only the slot assignment free.  Only frame 0 is loaded."""
    n = len(items)
    best = float("inf")
    for s in itertools.product(range(m), repeat=n):
        loads = [0.0] * m
        for i, k in enumerate(s):
            loads[k] += items[i]
        cost = sum(F(M, n_ctu) for M in loads)
        best = min(best, cost)
    return best


CASES = [
    {"m": 2, "B": 100, "items": [33, 33, 34, 33, 33, 34], "expect_solvable": True},
    {"m": 2, "B": 100, "items": [31, 31, 31, 31, 31, 45], "expect_solvable": False},
    {"m": 3, "B": 100, "items": [33, 34, 33] * 3, "expect_solvable": True},
    {"m": 3, "B": 100, "items": [33] * 8 + [36], "expect_solvable": False},
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    cases = CASES[:2] if args.smoke else CASES
    rows = []
    for c in cases:
        m, B, items = c["m"], c["B"], c["items"]
        n_ctu = math.floor(m * B / 2) + 1          # > mB/2 => convex window
        solvable = three_partition_solvable(items, m, B)
        target = m * F(B, n_ctu)
        oa = pap_opt_frame_dim(items, m, n_ctu)
        ob = pap_opt_slot_dim(items, m, n_ctu)
        tol = 1e-9 * max(1.0, target)
        # precondition: every achievable load sits inside the convex window
        max_load = float(sum(items))
        rows.append({
            "m": int(m), "B": int(B), "items": list(items),
            "n_ctu": int(n_ctu),
            "convex_window_ok": bool(max_load < 2 * n_ctu),
            "items_in_open_quarter_half": bool(
                all(B / 4 < a < B / 2 for a in items)),
            "sum_is_mB": bool(sum(items) == m * B),
            "three_partition_solvable": bool(solvable),
            "expect_solvable": bool(c["expect_solvable"]),
            "solvability_agrees_with_expectation": bool(
                solvable == c["expect_solvable"]),
            "target_mF_B": target,
            "pap_opt_frame_dim": oa,
            "pap_opt_slot_dim": ob,
            "frame_dim_hits_target": bool(abs(oa - target) <= tol),
            "slot_dim_hits_target": bool(abs(ob - target) <= tol),
            "equivalence_frame_dim_ok": bool(
                (abs(oa - target) <= tol) == solvable),
            "equivalence_slot_dim_ok": bool(
                (abs(ob - target) <= tol) == solvable),
        })

    ok = (all(r["equivalence_frame_dim_ok"] and r["equivalence_slot_dim_ok"]
              and r["solvability_agrees_with_expectation"]
              and r["convex_window_ok"]
              and r["items_in_open_quarter_half"]
              and r["sum_is_mB"] for r in rows))

    out = {
        "protocol": {
            "probe": "R208 brute-force audit of the PAP hardness reduction",
            "gate": "Sec.1.5.7 G2 (two-sided equivalence, not restatement)",
            "method": "exhaustive enumeration of all phi (K=1) / s (phi=0) maps",
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "all_cases_verified": bool(ok),
            "n_cases": len(rows),
            "note": ("equivalence_frame_dim_ok / equivalence_slot_dim_ok are "
                     "the two-sided statement: PAP optimum == m*F(B) IFF "
                     "3-PARTITION solvable.  Both directions are covered "
                     "because the brute force enumerates the true optimum and "
                     "compares it to m*F(B) for SOLVABLE and UNSOLVABLE "
                     "instances at the same (m, B)."),
        },
        "cases": rows,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "pap_reduction_bruteforce.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    md = [
        "# R208 -- brute-force audit of the PAP hardness reduction",
        "",
        "Exhaustive enumeration of every frame-phase (K=1) and slot-phase "
        "(phi=0, K=m) map on small instances; the claim under test is the "
        "two-sided equivalence, not one direction.",
        "",
        "| m | items | solvable | expect | frame-dim = mF(B) | slot-dim = mF(B) | convex ok | equivalence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            "| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                r["m"], " ".join(str(a) for a in r["items"]),
                r["three_partition_solvable"], r["expect_solvable"],
                r["frame_dim_hits_target"], r["slot_dim_hits_target"],
                r["convex_window_ok"],
                r["equivalence_frame_dim_ok"] and r["equivalence_slot_dim_ok"]))
    md += ["", f"all cases verified: **{ok}**",
           "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "pap_reduction_bruteforce.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    for r in rows:
        print(f"m={r['m']} items={r['items']} solvable={r['three_partition_solvable']}"
              f" frame={r['frame_dim_hits_target']} slot={r['slot_dim_hits_target']}"
              f" equiv={r['equivalence_frame_dim_ok'] and r['equivalence_slot_dim_ok']}")
    print("all cases verified:", ok)
    print(f"saved artifacts/legacy_5g/logs/pap_reduction_bruteforce.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
