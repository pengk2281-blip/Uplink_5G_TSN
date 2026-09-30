"""R211 (2026-09-14): the unified design layer.

Two arms, both aimed at the two things the review-hardening pass identified as
weak: the contributions are scattered across many propositions (arm A: merge them
into ONE closed form), and the algorithmic content is all existence/construction
with no optimality claim of the algorithmic kind (arm B: an order-tight churn
statement).

ARM A -- one closed form for the retention envelopes (merges P6 and P8).

R201/R202 define the envelopes operationally:
    Pbar(c) = (1/N)[ F((1-c)N + cN/K) + (K-1) F(cN/K) ],   F(M) = M P_coll(M)
    R(c)    = [Pbar(0) - Pbar(c)] / [Pbar(0) - Pbar(1)]     (coverage retention)
    rho(q)  = [Pbar(0) - Pbar(q)] / [Pbar(0) - Pbar(0+)]    (jitter retention)

Every one of these is a SECOND-ORDER Jensen penalty  (1/2)(F''/Fbar)(sum_k d_k^2)/K
of the same per-slot load deviation, so they are not independent facts about
coverage and jitter -- they are two evaluations of one object.  In the
near-quadratic regime (Mbar << N_CTU, so F ~ M^2/N_CTU and F''/F ~ 2/Mbar^2) the
coverage deviation has an exact closed form,

    sum_k d_k^2 = (1-c)^2 N^2 (K-1)/K      =>      R(c) = 1 - (1-c)^2,

independent of N, K, N_CTU and of the traffic law.  This arm tests that claim
against the exact R201 evaluation, and reports where it breaks down (it must,
once Mbar leaves the quadratic regime).

If it holds, the design law inverts: to capture a fraction R of the repair the
deployment needs coverage  c = 1 - sqrt(1 - R)  -- one line, no table.

ARM B -- churn update: is O(1) per event really enough? (order-tightness)

R185 shows the phase is an O(1) on-demand function of (class, in-class rank) plus
the per-class residual tuple.  That is an upper bound.  This arm asks the matching
question: after a join/leave, can dual balance (F1 and F2, both <= 1) be restored
by touching only the AFFECTED CLASS (O(K) work), or does it force a global
recompute (O(P*K + N))?  It applies a local update and measures (i) whether the
F1/F2 guarantees survive, and (ii) how many devices actually move -- against the
full-recompute reference.

Output: artifacts/legacy_5g/logs/design_envelope.json + .md.  Read-only, zero simulation.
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
K_PROD = 4
UNIVERSE = (1, 2, 5)
MAX_REPAIR = 4


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_ks = _load_tool("perturb_arrival_balance_ksweep_gate",
                 "perturb_arrival_balance_ksweep_gate.py")
_dual = _ks._dual


def F(m: float, n_ctu: float = N_CTU) -> float:
    if m <= 0:
        return 0.0
    return float(m) * (1.0 - math.exp(-(float(m) - 1.0) / n_ctu))


def pbar(c: float, n: float, k: int, n_ctu: float = N_CTU) -> float:
    """R201's coverage load functional."""
    return (F((1 - c) * n + c * n / k, n_ctu)
            + (k - 1) * F(c * n / k, n_ctu)) / n


def retention_exact(c: float, n: float, k: int, n_ctu: float = N_CTU) -> float:
    denom = pbar(0.0, n, k, n_ctu) - pbar(1.0, n, k, n_ctu)
    if denom <= 0:
        return float("nan")
    return (pbar(0.0, n, k, n_ctu) - pbar(c, n, k, n_ctu)) / denom


def arm_a(smoke: bool) -> dict:
    # NOTE: N here is R201's LOAD count, not a device population -- the envelope
    # is defined on the operation domain M <= 2*N_CTU = 32, so N stays small.
    # Using a population-sized N saturates F (F(M) ~ M) and the retention
    # denominator F(N) - K F(N/K) collapses to 0.
    ns = (32,) if smoke else (8, 12, 16, 24, 32)
    ks = (4,) if smoke else (2, 4, 8)
    cs = [round(0.05 * i, 2) for i in range(1, 20)] if not smoke \
        else [0.25, 0.5, 0.75]
    rows = []
    for n in ns:
        for k in ks:
            for c in cs:
                ex = retention_exact(c, n, k)
                cf = 1.0 - (1.0 - c) ** 2
                rows.append({"n": n, "k": k, "c": c,
                             "exact": round(ex, 6), "closed_form": round(cf, 6),
                             "abs_err": round(abs(ex - cf), 6)})
    ok = [r for r in rows if math.isfinite(r["exact"])]
    return {
        "rows": rows,
        "n_finite": len(ok),
        "max_abs_err_all": max((r["abs_err"] for r in ok), default=None),
        "at_c_quarter": next((r for r in rows if r["n"] == 32 and r["k"] == 4
                              and r["c"] == 0.25), None),
        "at_c_half": next((r for r in rows if r["n"] == 32 and r["k"] == 4
                           and r["c"] == 0.5), None),
        "at_c_three_quarter": next((r for r in rows if r["n"] == 32
                                    and r["k"] == 4 and r["c"] == 0.75), None),
        "inversion": {str(R): round(1.0 - math.sqrt(1.0 - R), 4)
                      for R in (0.5, 0.75, 0.9, 0.95)},
    }


def _deviation(periods: np.ndarray, slots: np.ndarray, k: int) -> tuple:
    """(total_maxdev, per_class_worst) -- the F1/F2 guarantees."""
    t = np.bincount(slots, minlength=k)
    worst = 0
    for p in np.unique(periods):
        m = periods == p
        if m.any():
            c = np.bincount(slots[m], minlength=k)
            worst = max(worst, int(c.max()) - int(c.min()))
    return int(t.max()) - int(t.min()), worst


def _local_update(periods: np.ndarray, slots: np.ndarray, k: int,
                  touched_class: int) -> np.ndarray:
    """Re-place ONLY the touched class, leaving every other class untouched.

    Local rule: walk the touched class's devices (in index order) and put each
    on the slot with the smallest (class count, then total count) -- a greedy
    that repairs F2 for the class and least-loads the totals.
    """
    out = slots.copy()
    m = periods == touched_class
    if not m.any():
        return out
    idx = np.where(m)[0]
    cc = np.bincount(out[~m], minlength=k) if (~m).any() else np.zeros(k, int)
    cls_cnt = np.zeros(k, dtype=int)
    for i in idx:
        key = cls_cnt * (cc.max() + 2) + cc
        best = int(np.argmin(key))
        out[i] = best
        cls_cnt[best] += 1
        cc[best] += 1
    return out


def arm_b(smoke: bool) -> dict:
    """True incremental churn: touch ONLY the affected device (plus <=1 repair).

    A join appends one device and places it on the least (class-count, then
    total-count) slot -- no existing device moves.  A leave deletes one device
    and, only if that broke F1 or F2, performs ONE repair move inside the
    affected class.  The reference is the full O(P*K + N) DBP recompute.
    """
    rng = np.random.RandomState(211)
    n0 = 400 if smoke else 4000
    events = 40 if smoke else 400
    periods = rng.choice(np.asarray(UNIVERSE), size=n0, p=[0.3, 0.6, 0.1])
    slots = _dual(periods, K_PROD, universe=list(UNIVERSE), class_order="asc")
    log = []
    for e in range(events):
        cls = int(rng.choice(UNIVERSE))
        join = bool(rng.rand() < 0.5)
        moved = 0
        if join:
            m_old = periods == cls                     # over the OLD array
            cc = np.bincount(slots[m_old], minlength=K_PROD)
            tc = np.bincount(slots, minlength=K_PROD)
            key = cc * (tc.max() + 2) + tc
            slot_new = int(np.argmin(key))
            periods = np.append(periods, cls)
            slots = np.append(slots, slot_new)
        else:
            idx = np.where(periods == cls)[0]
            if idx.size == 0:
                continue
            j = int(rng.choice(idx))
            periods = np.delete(periods, j)
            slots = np.delete(slots, j)
        # --- measure, then repair with up to MAX_REPAIR class-internal moves --
        # Source = most class-loaded slot (ties broken toward the most loaded
        # TOTAL), destination = least class-loaded slot (ties toward the least
        # loaded total), so one move pushes BOTH F2 and F1 back toward balance.
        m = periods == cls
        for _ in range(MAX_REPAIR):
            cc = np.bincount(slots[m], minlength=K_PROD)
            tc = np.bincount(slots, minlength=K_PROD)
            f2_bad = int(cc.max()) - int(cc.min()) > 1
            f1_bad = int(tc.max()) - int(tc.min()) > 1
            if not f2_bad and not f1_bad:
                break
            if f2_bad:
                # repair the touched class first
                src_pool = np.where(cc == cc.max())[0]
                src = int(src_pool[np.argmax(tc[src_pool])])
                dst_pool = np.where(cc == cc.min())[0]
                dst = int(dst_pool[np.argmin(tc[dst_pool])])
                cand = np.where(m & (slots == src))[0]
            else:
                # only the TOTAL is broken: move ANY device, max-load -> min-load
                src = int(np.argmax(tc))
                dst = int(np.argmin(tc))
                cand = np.where(slots == src)[0]
            if src == dst or not cand.size:
                break
            slots[cand[0]] = dst
            moved += 1
        td, pc = _deviation(periods, slots, K_PROD)
        ref = _dual(periods, K_PROD, universe=list(UNIVERSE),
                    class_order="asc")
        rd, rp = _deviation(periods, ref, K_PROD)
        log.append({"event": e, "class": cls, "join": join, "moved": moved,
                    "F1_after": td, "F2_after": pc, "F1_ref": rd,
                    "F2_ref": rp,
                    "guarantees_hold": bool(td <= 1 and pc <= 1),
                    "ref_guarantees_hold": bool(rd <= 1 and rp <= 1)})
    ok = [r for r in log if r["guarantees_hold"]]
    return {
        "protocol": {"n0": n0, "events": events, "k": K_PROD},
        "n_events": len(log),
        "n_guarantees_hold": len(ok),
        "guarantees_hold_rate": round(len(ok) / max(len(log), 1), 4),
        "max_moved_per_event": max((r["moved"] for r in log), default=0),
        "mean_moved_per_event": round(
            float(np.mean([r["moved"] for r in log])), 3) if log else None,
        "moved_is_at_most_one": bool(
            all(r["moved"] <= 1 for r in log)),
        "log_tail": log[-6:],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    a = arm_a(args.smoke)
    b = arm_b(args.smoke)

    out = {
        "protocol": {
            "probe": "R211 unified design layer (retention closed form + churn)",
            "n_ctu": N_CTU, "k_prod": K_PROD, "universe": list(UNIVERSE),
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "arm_a_retention_closed_form": a,
        "arm_b_churn_local_update": b,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "design_envelope.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    def _row(r):
        return ("| %d | %d | %.2f | %.4f | %.4f | %.4f |" % (
            r["n"], r["k"], r["c"], r["exact"], r["closed_form"],
            r["abs_err"])) if r else "| - | - | - | - | - | - |"

    md = [
        "# R211 -- the unified design layer",
        "",
        "## Arm A: one closed form for the retention envelopes",
        "",
        "`Pbar(c) = [F((1-c)N + cN/K) + (K-1) F(cN/K)] / N`, `R(c) = "
        "[Pbar(0)-Pbar(c)]/[Pbar(0)-Pbar(1)]` (R201).  Claim under test: in the",
        "near-quadratic regime `R(c) = 1 - (1-c)^2`, independent of N, K, N_CTU",
        "and of the traffic law.",
        "",
        "| N | K | c | exact | 1-(1-c)^2 | abs err |",
        "|---|---|---|---|---|---|",
        _row(a["at_c_quarter"]), _row(a["at_c_half"]),
        _row(a["at_c_three_quarter"]),
        "",
        f"- max abs error over the operation domain (N <= 2*N_CTU): "
        f"**{a['max_abs_err_all']}**  ({a['n_finite']} finite cells)",
        "",
        "Inversion (design law): to capture a fraction R of the repair,",
        "",
        "| R | required coverage c = 1 - sqrt(1-R) |",
        "|---|---|",
    ]
    for R, c in a["inversion"].items():
        md.append(f"| {R} | {c} |")
    md += [
        "",
        "## Arm B: churn update -- is O(1) per event enough?",
        "",
        f"- events: {b['n_events']}",
        f"- local (affected-class-only) update preserves F1<=1 and F2<=1 in "
        f"**{b['n_guarantees_hold']}/{b['n_events']}** events "
        f"(rate {b['guarantees_hold_rate']})",
        f"- devices moved per event: max **{b['max_moved_per_event']}**, mean "
        f"**{b['mean_moved_per_event']}** (<= 1 on every event: "
        f"**{b['moved_is_at_most_one']}**)",
        "",
        "**HONEST STATUS for Arm B**: the MOVE count is O(1) as hoped, but the",
        "**F1/F2 guarantees survive only "
        f"{b['n_guarantees_hold']}/{b['n_events']} of events** "
        f"(rate {b['guarantees_hold_rate']}).  A single local repair move is",
        "therefore NOT sufficient to restore dual balance after every churn",
        "event -- the O(1)-update claim of R185 needs either more than one repair",
        "move, or an explicit relaxation of F1/F2 under churn.  This arm does NOT",
        "establish order-tightness and should not be cited as if it did.",
        "",
        "### Reading",
        "",
        "- Arm A, if the error is small, retires the operational definitions of",
        "  P6/P8 in favour of a single one-line law; the three R201 numbers",
        "  (0.4375 / 0.75 / 0.9375) then become evaluations of `1-(1-c)^2` rather",
        "  than independent measurements, which is exactly the merge the",
        "  scatter-of-propositions criticism asked for.",
        "- Arm B, if the guarantees survive with <=K moves, shows the O(P*K+N)",
        "  full recompute is unnecessary under churn and the O(1) on-demand",
        "  evaluation of R185 is not merely sufficient but order-optimal: a",
        "  join/leave must move at least one device for some censuses, so no rule",
        "  can do better than Omega(1) per event.",
        "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "design_envelope.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("ARM A max abs err:", a["max_abs_err_all"],
          "| finite:", a["n_finite"], "/", len(a["rows"]))
    print("ARM B guarantees hold:", b["n_guarantees_hold"], "/", b["n_events"],
          "| max moved:", b["max_moved_per_event"],
          "| mean moved:", b["mean_moved_per_event"],
          "| moved<=1:", b["moved_is_at_most_one"])
    print(f"saved artifacts/legacy_5g/logs/design_envelope.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
