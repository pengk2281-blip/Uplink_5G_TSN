"""R215 (2026-09-14): DBP is minimax-optimal for the dual-balance guarantee.

R210 showed that a census-free rule is Theta(N) in the worst census while DBP is
O(1).  That leaves the matching question, which this closes: is O(1) the BEST
achievable, or does some smarter rule have a smaller worst case?

LOWER BOUND (rule-independent).  Fix a census and a class c.  For ANY placement,
the K per-slot counts of class c are non-negative integers summing to n_c.  If K
does not divide n_c they cannot all be equal, so max - min >= 1.  The identical
argument applied to the totals gives max - min >= 1 whenever K does not divide N.
Neither bound mentions the rule, so no rule -- randomised, census-free, or
otherwise -- can beat 1 on either axis once the divisibility fails.

UPPER BOUND.  DBP attains <= 1 on BOTH axes for EVERY census (P3 / R182e), in
O(P*K + N) time, with no RNG and no signalling.

Therefore DBP is minimax-optimal with value exactly 1 on both axes: the worst-case
guarantee cannot be improved, and it is attained by a rule that needs neither
randomisation nor super-linear time.  Together with R210 (census-free => Theta(N))
and R211 (a move-based incremental repair cannot restore dual balance), the
algorithm side closes: the census is necessary, its O(P*K) maintenance is
necessary, and the global greedy is optimal.

Verified here by EXHAUSTIVE enumeration: for small populations all K^N placements
are evaluated, so "no rule can do better" is checked directly rather than argued.

Output: artifacts/legacy_5g/logs/dual_balance_optimality.json + .md.  Read-only, zero simulation.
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
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def _load_tool(name: str, filename: str):
    import importlib.util
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_ks = _load_tool("perturb_arrival_balance_ksweep_gate",
                 "perturb_arrival_balance_ksweep_gate.py")
_dual = _ks._dual

CASES = [
    # (N, census as a tuple of periods, universe, K)
    (6, (1, 1, 1, 2, 2, 2), (1, 2), 2),
    (7, (1, 1, 1, 1, 2, 2, 2), (1, 2), 2),
    (6, (1, 1, 1, 2, 2, 2), (1, 2), 3),
    (7, (1, 1, 2, 2, 2, 5, 5), (1, 2, 5), 3),
    (9, (1, 1, 1, 2, 2, 2, 5, 5, 5), (1, 2, 5), 3),
    (8, (1, 1, 1, 1, 2, 2, 2, 2), (1, 2), 4),
]


def _dev(periods, slots, k):
    t = np.bincount(slots, minlength=k)
    worst = 0
    for p in np.unique(periods):
        m = periods == p
        if m.any():
            c = np.bincount(slots[m], minlength=k)
            worst = max(worst, int(c.max()) - int(c.min()))
    return int(t.max()) - int(t.min()), worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    cases = CASES[:2] if args.smoke else CASES
    rows = []
    for n, census, uni, k in cases:
        periods = np.asarray(census, dtype=int)
        # exhaustive: every one of the k^n placements
        best_total, best_per = None, None
        joint_00 = False
        for combo in itertools.product(range(k), repeat=n):
            s = np.asarray(combo, dtype=int)
            td, pc = _dev(periods, s, k)
            best_total = td if best_total is None else min(best_total, td)
            best_per = pc if best_per is None else min(best_per, pc)
            if td == 0 and pc == 0:
                joint_00 = True
        dbp = _dual(periods, k, universe=list(uni), class_order="asc")
        d_td, d_pc = _dev(periods, dbp, k)
        div_n = (n % k == 0)
        div_all = all(int((periods == p).sum()) % k == 0
                      for p in np.unique(periods))
        lb_total = 0 if div_n else 1
        lb_per = 0 if div_all else 1
        rows.append({
            "N": n, "census": list(census), "K": k,
            "k_divides_N": bool(div_n),
            "k_divides_every_class": bool(div_all),
            "lower_bound_total": lb_total, "lower_bound_per_class": lb_per,
            "exhaustive_min_total": best_total,
            "exhaustive_min_per_class": best_per,
            "can_achieve_0_0": bool(joint_00),
            "dbp_total": d_td, "dbp_per_class": d_pc,
            "lower_bound_is_tight_total": bool(best_total == lb_total),
            "lower_bound_is_tight_per_class": bool(best_per == lb_per),
            "dbp_attains_the_minimum": bool(d_td == best_total
                                            and d_pc == best_per),
        })

    out = {
        "protocol": {
            "probe": "R215 DBP minimax-optimality for the dual-balance pair",
            "method": "exhaustive enumeration of all K^N placements",
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "n_cases": len(rows),
            "lower_bound_tight_total_everywhere": all(
                r["lower_bound_is_tight_total"] for r in rows),
            "lower_bound_tight_per_class_everywhere": all(
                r["lower_bound_is_tight_per_class"] for r in rows),
            "dbp_attains_the_minimum_everywhere": all(
                r["dbp_attains_the_minimum"] for r in rows),
            "0_0_achievable_only_when_divisible": all(
                r["can_achieve_0_0"] == (r["k_divides_N"]
                                         and r["k_divides_every_class"])
                for r in rows),
        },
        "rows": rows,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "dual_balance_optimality.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    v = out["verdicts"]
    md = [
        "# R215 -- DBP is minimax-optimal for the dual-balance guarantee",
        "",
        "Lower bound (rule-independent): the K per-slot counts of a class are",
        "integers summing to `n_c`, so if `K` does not divide `n_c` they cannot be",
        "equal and `max - min >= 1`; the same on the totals gives `>= 1` whenever",
        "`K` does not divide `N`.  Upper bound: DBP attains `<= 1` on both axes",
        "for every census in `O(P*K + N)` with no RNG.  So the minimax value is",
        "exactly 1 on both axes and DBP attains it.",
        "",
        "## Exhaustive check (all K^N placements evaluated)",
        "",
        "| N | census | K | K|N | K|n_c all | LB (total, per) | exhaustive min | DBP | tight | DBP minimal |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append("| %d | %s | %d | %s | %s | (%d, %d) | (%d, %d) | (%d, %d) | %s | %s |" % (
            r["N"], ",".join(str(x) for x in r["census"]), r["K"],
            r["k_divides_N"], r["k_divides_every_class"],
            r["lower_bound_total"], r["lower_bound_per_class"],
            r["exhaustive_min_total"], r["exhaustive_min_per_class"],
            r["dbp_total"], r["dbp_per_class"],
            r["lower_bound_is_tight_total"] and r["lower_bound_is_tight_per_class"],
            r["dbp_attains_the_minimum"]))
    md += [
        "",
        "## Verdicts",
        "",
        f"- lower bound tight on the TOTAL for every case: "
        f"**{v['lower_bound_tight_total_everywhere']}**",
        f"- lower bound tight on the PER-CLASS axis for every case: "
        f"**{v['lower_bound_tight_per_class_everywhere']}**",
        f"- DBP attains the enumerated minimum in every case: "
        f"**{v['dbp_attains_the_minimum_everywhere']}**",
        f"- `(0,0)` achievable exactly when `K | N` and `K | n_c` for all c: "
        f"**{v['0_0_achievable_only_when_divisible']}**",
        "",
        "## Why this closes the algorithm side",
        "",
        "Three results now interlock:",
        "",
        "1. **R210** -- a census-free rule is `Theta(N)` in the worst census;",
        "2. **R211** -- a move-based incremental repair cannot restore dual balance,",
        "   so the `O(P*K)` residual maintenance is genuinely required;",
        "3. **R215** (this) -- the `(<=1, <=1)` guarantee is minimax-optimal and DBP",
        "   attains it with no RNG in linear time.",
        "",
        "So the census is necessary, its maintenance cost is necessary, and the",
        "global greedy is optimal -- which turns the deployable rule from a",
        "reasonable engineering choice into the provably right one.",
        "",
        "**Honest boundary**: the lower bound is a counting argument, so it is",
        "elementary; what is not elementary is that DBP meets it on BOTH axes",
        "simultaneously for EVERY census (verified exhaustively here for small",
        "populations, and over the R184 grid for large ones).",
        "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "dual_balance_optimality.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("cases:", v["n_cases"])
    print("LB tight (total/per):", v["lower_bound_tight_total_everywhere"],
          "/", v["lower_bound_tight_per_class_everywhere"])
    print("DBP minimal everywhere:", v["dbp_attains_the_minimum_everywhere"])
    print("0,0 iff divisible:", v["0_0_achievable_only_when_divisible"])
    for r in rows:
        print("  N=%d K=%d census=%s LB=(%d,%d) min=(%d,%d) dbp=(%d,%d) %s" % (
            r["N"], r["K"], r["census"], r["lower_bound_total"],
            r["lower_bound_per_class"], r["exhaustive_min_total"],
            r["exhaustive_min_per_class"], r["dbp_total"], r["dbp_per_class"],
            "OK" if r["dbp_attains_the_minimum"] else "MISMATCH"))
    print(f"saved artifacts/legacy_5g/logs/dual_balance_optimality.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
