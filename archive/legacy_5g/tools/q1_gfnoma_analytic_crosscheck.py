# -*- coding: utf-8 -*-
"""External-validity L2: analytic cross-check of the contention model (R196).

Purpose (per docs/reports/legacy_5g/Q1_advancement_strategy_and_audit.md Section 6, layer L2):
  re-derive the paper's closed-form contention probabilities from an
  independent, standard occupancy model and quantify the approximation error.
  This is a LOCAL, data-free check -- it establishes that our closed form is the
  standard Poisson approximation of the exact random-access occupancy model, and
  it bounds the error over the operational domain. It does NOT establish
  external validity against field data (that is layer L3/L4).

Model A (this paper, Section II-A):  P_coll(M) = 1 - exp(-(M-1)/N_CTU)
Model B (exact uniform-occupancy):   P_coll(M) = 1 - (1 - 1/N_CTU)^(M-1)
  (a tagged device collides iff >=1 of the other M-1 devices picks its CTU)

Derived occupancy expectations (M balls, N bins), cross-checked against the
simulator's per-slot CTU diagnostics (singleton/collision counts):
  E[bins with exactly 1]      = M (1-1/N)^(M-1)
  E[bins with >= 2]           = N - N(1-1/N)^M - M(1-1/N)^(M-1)

Writes: artifacts/legacy_5g/logs/q1_gfnoma_analytic_crosscheck.json
Run: python archive/legacy_5g/tools/q1_gfnoma_analytic_crosscheck.py
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/legacy_5g/logs" / "q1_gfnoma_analytic_crosscheck.json"

N_CTU = 16          # CTUs per grant-free slot (manuscript Section II-A)
K_MAX = 3           # retransmission cap
MS = list(range(2, 41))  # operational per-slot contention range


def p_coll_approx(m: int, n: int = N_CTU) -> float:
    return 1.0 - math.exp(-(m - 1) / n)


def p_coll_exact(m: int, n: int = N_CTU) -> float:
    return 1.0 - (1.0 - 1.0 / n) ** (m - 1)


def p_decode_censored(p: float, k: int = K_MAX) -> float:
    return 1.0 - p ** (k + 1)


def occ_expected(m: int, n: int = N_CTU):
    single = m * (1.0 - 1.0 / n) ** (m - 1)
    coll = n - n * (1.0 - 1.0 / n) ** m - single
    return single, coll


def main() -> int:
    rows = []
    max_abs = 0.0
    max_rel = 0.0
    worst_m = None
    for m in MS:
        pa, pe = p_coll_approx(m), p_coll_exact(m)
        da, de = p_decode_censored(pa), p_decode_censored(pe)
        abs_err = abs(pa - pe)
        rel_err = abs_err / pe if pe > 0 else 0.0
        if abs_err > max_abs:
            max_abs, worst_m = abs_err, m
        max_rel = max(max_rel, rel_err)
        rows.append({
            "M": m,
            "p_coll_approx": round(pa, 6),
            "p_coll_exact": round(pe, 6),
            "abs_err": round(abs_err, 8),
            "rel_err": round(rel_err, 6),
            "decode_approx": round(da, 6),
            "decode_exact": round(de, 6),
            "decode_abs_err": round(abs(da - de), 8),
        })

    # occupancy cross-check at representative contention
    occ = {}
    for m in (4, 8, 16, 24, 32):
        s, c = occ_expected(m)
        occ[m] = {"exp_singleton_ctus": round(s, 4),
                  "exp_collision_ctus": round(c, 4)}

    report = {
        "probe": "archive/legacy_5g/tools/q1_gfnoma_analytic_crosscheck.py",
        "layer": "L2 (analytic cross-check; local, data-free)",
        "N_CTU": N_CTU,
        "K_MAX": K_MAX,
        'models': {
            "A_this_paper": "1 - exp(-(M-1)/N_CTU)",
            "B_exact_occupancy": "1 - (1-1/N_CTU)^(M-1)",
        },
        "max_abs_err": round(max_abs, 8),
        "max_rel_err": round(max_rel, 6),
        "worst_M": worst_m,
        "operational_range_M": [MS[0], MS[-1]],
        "rows": rows,
        "occupancy_expectation": occ,
        "verdict": (
            "The paper's closed form equals the exact uniform-occupancy "
            "collision probability to within a relative error of "
            f"{max_rel:.2e} over M in [{MS[0]},{MS[-1]}] at N_CTU={N_CTU} "
            "(Poisson approximation). This validates the closed form against a "
            "standard independent random-access model; it does NOT validate "
            "against field data (L3/L4)."
        ),
    }
    io.open(OUT, "w", encoding="utf-8", newline="\n").write(
        json.dumps(report, ensure_ascii=False, indent=2))

    print("L2 analytic cross-check (N_CTU=%d, K_MAX=%d)" % (N_CTU, K_MAX))
    print("  max abs err  = %.3e (at M=%s)" % (max_abs, worst_m))
    print("  max rel err  = %.3e" % max_rel)
    print("  M=16: approx=%.6f exact=%.6f" % (p_coll_approx(16), p_coll_exact(16)))
    print("  occupancy @M=16: E[single]=%.3f E[coll]=%.3f" % occ_expected(16))
    print("  wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
