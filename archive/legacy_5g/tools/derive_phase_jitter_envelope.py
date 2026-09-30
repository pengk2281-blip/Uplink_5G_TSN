# -*- coding: utf-8 -*-
"""
R202 (2026-09-14): closed-form phase-jitter robustness envelope for the
arrival-balanced phase family (companion to R201's coverage envelope).

Model
-----
Full-coverage balanced placement (c=1): each of the N periodic devices is
assigned a target GF slot by the index-mod rule, n = N/K devices per slot.
Each device then lands on its target slot with probability 1-q and slips to a
neighbour slot (+1/-1, q/2 each) with probability q -- a symmetric phase
jitter (one-slot granularity, the smallest misplacement unit).

Slot-k load is therefore the exact convolution
    M_k = B0 + B1 + B2,
    B0 ~ Bin(n, 1-q)   (devices whose target is k and stay),
    B1 ~ Bin(n, q/2)   (devices whose target is k-1 and slip right),
    B2 ~ Bin(n, q/2)   (devices whose target is k+1 and slip left),
so E[M_k] = n (unchanged, symmetry) but Var[M_k] > 0.

With the load-weighted collision functional
    F(M) = M * P_coll(M),   P_coll(M) = 1 - (1 - 1/N_CTU)^{M-1},
the jittered mean collision is computed EXACTLY by full enumeration of the
trinomial convolution (n <= 8 in the operation domain, so enumeration is
trivial), and is also compared against the second-order Taylor estimate
    E[F(M_k)] ~= F(n) + (1/2) F''(n) Var[M_k].

The capture-retention ratio
    rho(q) = [ bar_P(0) - bar_P(q) ] / [ bar_P(0) - bar_P(0+) ],
where bar_P(0) is the aligned baseline (all N on slot 0) and bar_P(0+) the
jitter-free balanced placement, quantifies how much of the balanced repair
survives a phase error probability q.

Output
------
artifacts/legacy_5g/logs/phase_jitter_envelope.json / .md
"""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import json
import math
import os

K = 4            # mcg_ctu_slots
NCTU = 16.0      # CTU per slot
QS = [0.0, 0.05, 0.1, 0.25, 0.5]
NVALS = [8, 16, 24, 32]   # operation domain N <= 2*N_CTU


def pcoll(m):
    if m <= 0:
        return 0.0
    return 1.0 - (1.0 - 1.0 / NCTU) ** (m - 1.0)


def F(m):
    return m * pcoll(m)


def F_pp(m):
    """Second derivative of F (analytic)."""
    if m <= 0:
        return 0.0
    a = 1.0 - 1.0 / NCTU
    ln_a = math.log(a)
    return (a ** (m - 1.0)) * (-2.0 * ln_a - m * ln_a * ln_a)


def binom_pmf(n, p):
    if p <= 0.0:
        return {0: 1.0}
    if p >= 1.0:
        return {n: 1.0}
    out = {}
    for k in range(0, n + 1):
        out[k] = math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))
    return out


def conv2(d1, d2):
    out = {}
    for k1, p1 in d1.items():
        for k2, p2 in d2.items():
            out[k1 + k2] = out.get(k1 + k2, 0.0) + p1 * p2
    return out


def slot_load_pmf(n, q):
    d = binom_pmf(n, 1.0 - q)
    d = conv2(d, binom_pmf(n, q / 2.0))
    d = conv2(d, binom_pmf(n, q / 2.0))
    return d


def EF_slot(n, q):
    """Exact E[F(M_k)] by enumeration."""
    d = slot_load_pmf(n, q)
    return sum(F(m) * p for m, p in d.items())


def var_slot(n, q):
    return n * q * (1.0 - q) + 2.0 * n * (q / 2.0) * (1.0 - q / 2.0)


def bar_p_aligned(N):
    return F(N) / N


def bar_p_balanced_jitter(N, q):
    n = N // K
    return (K * EF_slot(n, q)) / N


res = {}
for N in NVALS:
    n = N // K
    row = {}
    p0 = bar_p_aligned(N)
    p_bal0 = bar_p_balanced_jitter(N, 0.0)
    delta = p0 - p_bal0
    for q in QS:
        p_q = bar_p_balanced_jitter(N, q)
        rho = (p0 - p_q) / delta if delta > 0 else float("nan")
        # second-order Taylor estimate of E[F(M_k)] for cross-check
        taylor_EF = F(n) + 0.5 * F_pp(n) * var_slot(n, q)
        taylor_pq = (K * taylor_EF) / N
        row[str(q)] = {
            "bar_p_exact": round(p_q, 5),
            "bar_p_taylor2": round(taylor_pq, 5),
            "taylor_err": round(abs(p_q - taylor_pq), 6),
            "rho_capture_retention": round(rho, 5),
        }
    res[str(N)] = {
        "n_per_slot": n,
        "bar_p_aligned": round(p0, 5),
        "bar_p_balanced_q0": round(p_bal0, 5),
        "delta": round(delta, 5),
        "by_q": row,
    }

# headline numbers: worst-case (largest q=0.5) retention across operation domain
worst = min(res[str(N)]["by_q"]["0.5"]["rho_capture_retention"] for N in NVALS)
typ = res["32"]["by_q"]

out = {
    "script": "archive/legacy_5g/tools/derive_phase_jitter_envelope.py",
    "params": {"K": K, "N_CTU": NCTU, "qs": QS, "Nvals": NVALS,
               "jitter_model": "each device slips +-1 slot w.p. q/2 each (symmetric)"},
    'results': res,
    "conclusion": {
        "rho_at_q0.25_over_domain": [res[str(N)]["by_q"]["0.25"]["rho_capture_retention"]
                                     for N in NVALS],
        "rho_at_q0.5_over_domain": [res[str(N)]["by_q"]["0.5"]["rho_capture_retention"]
                                    for N in NVALS],
        "worst_case_retention_q0.5": round(worst, 4),
        "taylor2_max_err": max(res[str(N)]["by_q"][str(q)]["taylor_err"]
                               for N in NVALS for q in QS),
        "statement": ("collision-domain capture retention stays >= %.3f even when "
                      "half of the devices misplace by one slot (q=0.5); at the "
                      "more realistic q=0.25 it stays >= %.3f. Phase jitter is a "
                      "second-order (Jensen-variance) penalty, not a first-order "
                      "one: the symmetric slip leaves expected slot loads invariant."
                      % (worst, min(res[str(N)]["by_q"]["0.25"]["rho_capture_retention"]
                                    for N in NVALS))),
    },
}

os.makedirs("artifacts/legacy_5g/logs", exist_ok=True)
with open("artifacts/legacy_5g/logs/phase_jitter_envelope.json", "w", encoding="utf-8") as j:
    json.dump(out, j, indent=2, ensure_ascii=False)

md = []
md.append("# Phase-jitter robustness envelope (R202)")
md.append("")
md.append("Jitter model: each device slips +-1 GF slot with probability q/2 each "
          "(symmetric). K=%d, N_CTU=%d. Exact trinomial convolution (no Taylor "
          "approximation in the headline numbers)." % (K, NCTU))
md.append("")
for N in NVALS:
    r = res[str(N)]
    md.append("## N=%d (n=%d/slot); aligned=%.4f, balanced(q=0)=%.4f, Delta=%.4f"
              % (N, r["n_per_slot"], r["bar_p_aligned"], r["bar_p_balanced_q0"], r["delta"]))
    md.append("")
    md.append("| q | bar_P exact | Taylor2 | |err| | rho retention |")
    md.append("| --- | --- | --- | --- | --- |")
    for q in QS:
        b = r["by_q"][str(q)]
        md.append("| %.2f | %.5f | %.5f | %.6f | %.5f |"
                  % (q, b["bar_p_exact"], b["bar_p_taylor2"], b["taylor_err"],
                     b["rho_capture_retention"]))
    md.append("")
md.append("## Conclusion")
md.append("")
md.append(out["conclusion"]["statement"])
md.append("")
md.append("Max |Taylor2 - exact| over the grid: %.6f (the second-order Jensen "
          "formula is an accurate closed form in the operation domain)."
          % out["conclusion"]["taylor2_max_err"])
with open("artifacts/legacy_5g/logs/phase_jitter_envelope.md", "w", encoding="utf-8") as m:
    m.write("\n".join(md))

print(json.dumps(out["conclusion"], indent=2))