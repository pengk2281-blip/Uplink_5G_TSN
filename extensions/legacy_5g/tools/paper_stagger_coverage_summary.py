"""R181 coverage-gate summary (paired stats + capture medians, TCCN G0 source).

Reads artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json (cells, 5 seeds x 300 sf) and
writes artifacts/legacy_5g/logs/stagger_coverage_summary.json + .md.  Values used by the
manuscript (Sec.V-C) and by extensions/legacy_5g/tools/verify_manuscript_numbers.py (G0).

Rounding convention identical to the manuscript/G0: means and 95% CI
halfwidths print as int(round(x)); capture medians round to 2 decimals.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "artifacts/legacy_5g/logs" / "perturb_stagger_coverage_gate.json"
OUT = ROOT / "artifacts/legacy_5g/logs" / "stagger_coverage_summary.json"
OUT_MD = ROOT / "artifacts/legacy_5g/logs" / "stagger_coverage_summary.md"

_TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t_crit(n: int) -> float:
    return float(_TCRIT.get(n - 1, 1.96))


def stats(vals):
    a = np.asarray(vals, dtype=float)
    n = int(a.size)
    mean = float(a.mean())
    if n > 1:
        sd = float(a.std(ddof=1))
        hw = float(t_crit(n) * sd / np.sqrt(n))
    else:
        sd = hw = float("nan")
    return {"n": n, "mean": mean, "hw95": hw, "sd": sd}


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    cells = d["cells"]
    keys = ("heavy_beta", "heavy_poisson")
    phis = (0.75, 1.0)
    covers = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)

    def get(key, phi, cov):
        return [c["e2e_success"]["aos_cqf"] for c in cells
                if c["scenario"] == key and abs(c["phi"] - phi) < 1e-9
                and abs(c["cover"] - cov) < 1e-9]

    summary = {}
    capture = {}
    penalty = {}
    for key in keys:
        summary[key] = {}
        for phi in phis:
            summary[key][str(phi)] = {}
            e0 = np.asarray(get(key, phi, 0.0), dtype=float)
            e1 = np.asarray(get(key, phi, 1.0), dtype=float)
            for cov in covers:
                s = stats(get(key, phi, cov))
                summary[key][str(phi)][str(cov)] = {
                    "e2e_mean": s["mean"], "e2e_hw95": s["hw95"],
                }
            for cov in (0.25, 0.5, 0.75):
                span = e1 - e0
                per = (np.asarray(get(key, phi, cov), dtype=float) - e0) / span
                capture[f"{key}_phi{phi}_c{cov}"] = float(np.nanmedian(per))
            pdiff = stats(list(np.asarray(get(key, phi, 0.9)) - e1))
            penalty[f"{key}_phi{phi}"] = pdiff

    cap25 = [capture[f"{k}_phi{p}_c0.25"] for k in keys for p in phis]
    cap50 = [capture[f"{k}_phi{p}_c0.5"] for k in keys for p in phis]
    out = {
        "source": "artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json",
        "cells": len(cells),
        "summary": summary,
        "capture_median": capture,
        "capture_0_25_min_max": [float(min(cap25)), float(max(cap25))],
        "capture_0_50_min_max": [float(min(cap50)), float(max(cap50))],
        "penalty_0_9_minus_1_0": penalty,
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    lines = ["# R181 stagger-coverage summary (paired t-95% CI, 300 sf x 5 seeds)",
             "", "| scenario | phi | cover | e2e aos_cqf mean +- hw |", "| --- | --- | --- | --- |"]
    for key in keys:
        for phi in phis:
            for cov in covers:
                s = summary[key][str(phi)][str(cov)]
                lines.append(
                    f"| {key} | {phi} | {cov} | {s['e2e_mean']:.0f} +- {s['e2e_hw95']:.0f} |")
    lines.append("")
    lines.append("capture medians (per-seed): c0.25 "
                 f"{min(cap25):.2f}-{max(cap25):.2f}; c0.5 "
                 f"{min(cap50):.2f}-{max(cap50):.2f}")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
