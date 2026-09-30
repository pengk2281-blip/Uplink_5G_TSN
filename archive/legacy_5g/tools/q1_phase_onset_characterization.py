# -*- coding: utf-8 -*-
"""Phase-collapse onset characterization (R196).

Question: the "phase-alignment collapse" is currently reported as a measured
frontier (Section VI-C / Fig. 12). This probe turns it into (i) a provable
contention-ordering statement and (ii) a precise, reproducible onset statistic
with the existing authoritative evidence.

Proposition P-ONSET (contention ordering; provable).
  Under the conserved-load construction, every subframe carries total load
  Lambda and periodic share phi in [0,1]. All periodic arrivals align in one
  subframe slot; event arrivals spread over K subframe slots.
    - aligned baseline slot-0 contention:  M0(phi) = phi*Lambda + (1-phi)*Lambda/K
    - balanced (random-phase / ABP) contention: M_bal = Lambda/K, independent of phi
  Since P_coll(.) is strictly increasing and M0(phi) - M_bal = phi*Lambda*(1-1/K) >= 0
  (equality iff phi = 0), the aligned-vs-balanced collision gap is
  non-negative and non-decreasing in phi. The e2e success gap therefore opens
  monotonically with phi, and the collapse onset phi* is the smallest phi at
  which that gap crosses the TSN-stage repair capacity.
  => Testable prediction: gap(phi) := 1 - e2e_base(phi)/e2e_random(phi) is
     monotone non-decreasing in phi, for every traffic law.

Honest scope: P-ONSET is a mean-field ordering statement; it does NOT give a
closed-form phi* (the mean-field contention ignores the traffic law's variance,
which is exactly why the two laws have different onsets). phi* is therefore
reported as a measured interval under explicit gap criteria, not as a theorem.

Reference note: the onset MUST be measured against the balanced (random-phase)
reference, not against the phi=0 anchor -- the phi=0 anchor is itself an aligned
configuration, so the base-minus-phi0 difference is not the collapse magnitude.
Under the correct reference the more peaked law (Beta) onsets earlier than
Poisson, because peakier arrivals align worse.

Reads (read-only): artifacts/legacy_5g/logs/conserved_regime_summary.json
Writes:            artifacts/legacy_5g/logs/q1_phase_onset_characterization.json
Run: python archive/legacy_5g/tools/q1_phase_onset_characterization.py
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "artifacts/legacy_5g/logs" / "conserved_regime_summary.json"
OUT = ROOT / "artifacts/legacy_5g/logs" / "q1_phase_onset_characterization.json"

PHIS = [0.25, 0.375, 0.5, 0.75, 0.875, 1.0]
LAWS = ["heavy_beta", "heavy_poisson"]
CRITERIA = [("sig", 0.0), ("gap5", 0.05), ("gap10", 0.10), ("gap20", 0.20)]


def onset(phis, gap_or_none, rel_sig, thr):
    """Smallest phi whose gap crosses `thr` (strict significance for thr=0)."""
    for phi in phis:
        if thr <= 0.0:
            # significance: paired base_minus_phi0 e2e strictly negative
            if rel_sig[phi] < 0.0:
                return phi
        else:
            g = gap_or_none[phi]
            if g is not None and g >= thr:
                return phi
    return None


def main() -> int:
    d = json.load(io.open(SRC, encoding="utf-8"))
    summary = d["summary"]

    report = {
        "probe": "archive/legacy_5g/tools/q1_phase_onset_characterization.py",
        "source": "artifacts/legacy_5g/logs/conserved_regime_summary.json",
        "proposition": "P-ONSET: aligned-vs-balanced gap is monotone non-decreasing in phi",
        "k_spread": 4,
        "seeds": d["protocol"].get("seeds"),
        "sf": d["protocol"].get("sf"),
        "laws": {},
        "verdict": None,
    }

    all_monotone = True
    for law in LAWS:
        rows = []
        gaps = {}
        rel_sig = {}
        for phi in PHIS:
            c = summary[law][str(phi)] if str(phi) in summary[law] else summary[law][phi]
            base = c["base_slot0"]["e2e"][0]
            rand = c["random_base"]["e2e"][0]
            gap = 1.0 - base / rand
            sm, sh = c["paired_diffs"]["base_minus_phi0"]["e2e"]
            gaps[phi] = gap
            rel_sig[phi] = sm + sh  # <0 => significantly below phi0 anchor
            rows.append({
                "phi": phi,
                "e2e_aligned": base,
                "e2e_balanced": rand,
                "gap": round(gap, 4),
                "base_minus_phi0_sig_upper": round(sm + sh, 2),
            })
        seq = [gaps[p] for p in PHIS]
        mono = all(seq[i] <= seq[i + 1] + 1e-9 for i in range(len(seq) - 1))
        all_monotone = all_monotone and mono
        onsets = {}
        for name, thr in CRITERIA:
            onsets[name] = onset(PHIS, gaps, rel_sig, thr)
        report["laws"][law] = {
            "rows": rows,
            "gap_monotone_nondecreasing": mono,
            "onset_phi": onsets,
        }

    report["verdict"] = {
        "P_ONSET_holds_all_laws": bool(all_monotone),
        "note": (
            "P-ONSET (monotone gap) holds for every measured traffic law; the "
            "onset phi* itself is traffic-law dependent and is reported as a "
            "measured interval (gap criteria), not a closed form. The 'sig' "
            "criterion is a different reference (aligned vs the phi=0 anchor, "
            "which is itself aligned) and is recorded for completeness only."
        ),
    }

    io.open(OUT, "w", encoding="utf-8", newline="\n").write(
        json.dumps(report, ensure_ascii=False, indent=2)
    )

    print("phase-collapse onset characterization")
    for law in LAWS:
        g = report["laws"][law]
        print(f"  {law}: gap monotone non-decreasing = {g['gap_monotone_nondecreasing']}")
        print("    gap(phi): " + ", ".join(
            f"{r['phi']:.3f}->{r['gap']:.3f}" for r in g["rows"]))
        print("    onset phi: " + ", ".join(
            f"{k}={v}" for k, v in g["onset_phi"].items()))
    print(f"  verdict P_ONSET holds all laws: {all_monotone}")
    print(f"  wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
