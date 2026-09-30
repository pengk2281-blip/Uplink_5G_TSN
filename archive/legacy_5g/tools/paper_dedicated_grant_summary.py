"""R179 summary: paired-CI verdicts for the B1 dedicated-grant gate.

Reads artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json (R179), pairs the same-seed cells
against the same-seed phi=0 anchor of each mode and against the R173 srp /
base_slot0 rows (300 sf, seeds 42..46), and emits the pre-registered verdicts:

  B1-1 5G-side decomposition: det_lo_align aligned e2e loss vs phi0 at phi 0.75
        and 1.0 (zero periodic 5G loss, unchanged event contention) - if still
        significant, the residual is attributable to the TSN arrival burst.
  B1-2 dedicated grant alone is not the fix: det_lo_align vs det_hi_bal.
  B1-3 deterministic ceiling: det_hi_bal vs R173 srp (and vs phi0 anchor).
  B1-4 dedicated carve-out benefit: det_hi_align - det_lo_align.

Evidence: artifacts/legacy_5g/logs/dedicated_grant_summary.json.  Read-only.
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
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
PHIS = (0.0, 0.5, 0.75, 1.0)
MAIN = "aos_cqf"


def _load(rel: str) -> dict:
    return json.load(io.open(ROOT / rel, encoding="utf-8"))


def _ci(xs) -> tuple[float, float]:
    n = len(xs)
    m = mean(xs)
    s = stdev(xs) if n > 1 else 0.0
    h = (T95[n - 1] * s / math.sqrt(n)) if n > 1 else 0.0
    return m, h


def _e2e(cell: dict) -> int:
    return int(cell["e2e_success"][MAIN])


def _paired_diff(a_cells, b_cells) -> list[float]:
    by = {}
    for c in a_cells:
        by[c["seed"]] = _e2e(c)
    out = []
    for c in b_cells:
        if c["seed"] in by:
            out.append(by[c["seed"]] - _e2e(c))
    return out


def main() -> int:
    r179 = _load("artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json")
    r173 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json")
    cells = r179["cells"]
    summary = {}
    for sc_key in ("heavy_beta", "heavy_poisson"):
        scen = {}
        sc_cells = [c for c in cells if c["scenario"] == sc_key]
        for mode in ("det_lo_align", "det_hi_align", "det_hi_bal"):
            mode_rows = {}
            for phi in PHIS:
                xs = [c for c in sc_cells if c["mode"] == mode
                      and abs(c["phi"] - phi) < 1e-9]
                m, h = _ci([_e2e(c) for c in xs])
                g5, g5h = _ci([c["gb_total_5g"] for c in xs])
                mode_rows[str(phi)] = {
                    "e2e": [round(m, 1), round(h, 2)],
                    "gb_total_5g": [round(g5, 1), round(g5h, 2)],
                }
            scen[mode] = mode_rows
        # paired diffs
        pd = {}
        anchor_lo = [c for c in sc_cells if c["mode"] == "det_lo_align"
                     and abs(c["phi"]) < 1e-9]
        anchor_bal = [c for c in sc_cells if c["mode"] == "det_hi_bal"
                      and abs(c["phi"]) < 1e-9]
        for phi in (0.5, 0.75, 1.0):
            for mode in ("det_lo_align", "det_hi_align", "det_hi_bal"):
                sub = [c for c in sc_cells if c["mode"] == mode
                       and abs(c["phi"] - phi) < 1e-9]
                pd[f"{mode}@{phi}_minus_phi0"] = list(_ci(
                    _paired_diff(sub, anchor_lo)))
        r173_srp075 = [c for c in r173["cells"] if c["scenario"] == sc_key
                       and abs(c["phi"] - 0.75) < 1e-9 and c["col"] == "srp"]
        r173_srp1 = [c for c in r173["cells"] if c["scenario"] == sc_key
                     and abs(c["phi"] - 1.0) < 1e-9 and c["col"] == "srp"]
        r173_base075 = [c for c in r173["cells"]
                        if c["scenario"] == sc_key
                        and abs(c["phi"] - 0.75) < 1e-9
                        and c["col"] == "base_slot0"]
        r173_base1 = [c for c in r173["cells"] if c["scenario"] == sc_key
                      and abs(c["phi"] - 1.0) < 1e-9
                      and c["col"] == "base_slot0"]
        for tag, phi, rref in (("bal075", 0.75, r173_srp075),
                               ("bal1", 1.0, r173_srp1)):
            bal = [c for c in sc_cells if c["mode"] == "det_hi_bal"
                   and abs(c["phi"] - phi) < 1e-9]
            pd[f"det_hi_bal@{phi}_minus_srp"] = list(_ci(
                _paired_diff(bal, rref)))
        for tag, phi, rref in (("lo075", 0.75, r173_srp075),
                               ("lo1", 1.0, r173_srp1)):
            lo = [c for c in sc_cells if c["mode"] == "det_lo_align"
                  and abs(c["phi"] - phi) < 1e-9]
            pd[f"det_lo_align@{phi}_minus_srp"] = list(_ci(
                _paired_diff(lo, rref)))
        for phi in (0.75, 1.0):
            hi = [c for c in sc_cells if c["mode"] == "det_hi_align"
                  and abs(c["phi"] - phi) < 1e-9]
            lo = [c for c in sc_cells if c["mode"] == "det_lo_align"
                  and abs(c["phi"] - phi) < 1e-9]
            pd[f"hi_minus_lo@{phi}"] = list(_ci(_paired_diff(hi, lo)))
        summary[sc_key] = {"cells": scen, "paired": pd}
    out = {
        "protocol": {
            "source": "artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json (R179)",
            "reference": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173 srp/base)",
            "metric": "e2e_success[aos_cqf]",
            "seeds": list(SEEDS),
            "tool": "archive/legacy_5g/tools/paper_dedicated_grant_summary.py",
            "generated": datetime.now().isoformat(timespec="seconds"),
        },
        "summary": summary,
        "issues": list(r179.get("issues", [])),
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "dedicated_grant_summary.json"
    io.open(out_path, "w", encoding="utf-8").write(
        json.dumps(out, indent=1, default=str))
    print("wrote", out_path)
    for sc_key in ("heavy_beta", "heavy_poisson"):
        print("== %s e2e aos_cqf (5-seed mean +- 95%% CI)" % sc_key)
        hdr = "%-13s" % "mode"
        for phi in PHIS:
            hdr += " | %-4s" % str(phi)
        print(hdr)
        for mode in ("det_lo_align", "det_hi_align", "det_hi_bal"):
            row = "%-13s" % mode
            for phi in PHIS:
                v = summary[sc_key]["cells"][mode][str(phi)]["e2e"]
                row += " | %.0f+-%.0f" % (v[0], v[1])
            print(row)
        pd = summary[sc_key]["paired"]
        for k, v in pd.items():
            print("  %-40s %.0f +- %.0f" % (k, v[0], v[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
