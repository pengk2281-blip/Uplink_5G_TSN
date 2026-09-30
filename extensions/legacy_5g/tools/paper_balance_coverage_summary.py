"""R183 balance-coverage summary (paired stats, capture medians, c* floor).

Reads artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json (240 cells, 2 modes x 2
scenarios x phi {0.75,1.0} x 6 covers x 5 seeds x 300 sf) and writes
artifacts/legacy_5g/logs/balance_coverage_summary.json + .md.  Values feed Sec.V-C (deployment
rule under partial execution) and extensions/legacy_5g/tools/verify_manuscript_numbers.py (G0).

Rounding convention identical to the manuscript/G0: means and 95% CI
halfwidths print as int(round(x)); capture medians and shares round to 2/4
decimals respectively.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "artifacts/legacy_5g/logs" / "perturb_balance_coverage_gate.json"
OUT = ROOT / "artifacts/legacy_5g/logs" / "balance_coverage_summary.json"
OUT_MD = ROOT / "artifacts/legacy_5g/logs" / "balance_coverage_summary.md"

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


def _fmt(v, nd=0):
    return f"{v:.{nd}f}" if v is not None and v == v else "n/a"


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    cells = d["cells"]
    verdicts = d.get("verdicts", {})
    keys = ("heavy_beta", "heavy_poisson")
    phis = (0.75, 1.0)
    covers = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    modes = ("balance_dual_cover", "balance4_cover")

    def get(key, mode, phi, cov):
        return [c["e2e_success"]["aos_cqf"] for c in cells
                if c["scenario"] == key and c["mode"] == mode
                and abs(c["phi"] - phi) < 1e-9
                and abs(c["cover"] - cov) < 1e-9]

    out = {
        "source": "artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json",
        "cells": len(cells),
        "modes": list(modes),
        "tables": {},
        "capture_median": {},
        "coverage_floor": {},
        "paired": {},
        "gates": d.get("gates", {}),
        "generated": None,
    }
    for key in keys:
        out["tables"][key] = {}
        for mode in modes:
            out["tables"][key][mode] = {}
            for phi in phis:
                rows = {}
                for cov in covers:
                    s = stats(get(key, mode, phi, cov))
                    rows[str(cov)] = {
                        "e2e_mean": s["mean"], "e2e_hw95": s["hw95"],
                        "n": s["n"]}
                out["tables"][key][mode][str(phi)] = rows

    for key in keys:
        for phi in phis:
            e0 = np.asarray(get(key, "balance_dual_cover", phi, 0.0),
                            dtype=float)
            e1 = np.asarray(get(key, "balance_dual_cover", phi, 1.0),
                            dtype=float)
            for mode in modes:
                for cov in (0.25, 0.5, 0.75):
                    per = []
                    for a, b, c0 in zip(get(key, mode, phi, cov), e0, e1):
                        if abs(c0 - b) > 1e-9:
                            per.append((a - b) / (c0 - b))
                    out["capture_median"][
                        f"{key}_{mode}_phi{phi}_c{cov}"] = (
                        float(np.nanmedian(per)) if per else None)
            if "DBP_vs_SRp_partial_execution" in verdicts.get(
                    key, {}).get(str(phi), {}):
                v4 = verdicts[key][str(phi)]["DBP_vs_SRp_partial_execution"]
                out["coverage_floor"][f"{key}_phi{phi}"] = {
                    "c_star": v4["V4b_coverage_floor_c_star"],
                    "gate_c_star_le_0p5": v4["V4b_gate_c_star_le_0p5"],
                }

    # paired deltas vs the R181 SRp rows (machine source for Sec.V-C tokens)
    r181 = json.loads((ROOT / "artifacts/legacy_5g/logs" / "perturb_stagger_coverage_gate.json")
                      .read_text(encoding="utf-8"))
    srp181 = {}
    for x in r181["cells"]:
        srp181[(x["scenario"], x["phi"], x["cover"], x["seed"])] = \
            x["e2e_success"]["aos_cqf"]
    for key in keys:
        for phi in phis:
            dbp_c = {cov: np.asarray(get(key, "balance_dual_cover", phi, cov),
                                     dtype=float) for cov in covers}
            srp_c = {cov: np.asarray(
                [srp181[(key, phi, cov, s)] for s in (42, 43, 44, 45, 46)],
                dtype=float) for cov in covers}
            p = out["paired"][f"{key}_phi{phi}"] = {}
            for cov in (0.25, 0.5, 0.75):
                s = stats(list(dbp_c[cov] - srp_c[cov]))
                p[f"v4a_dbp_minus_srp_c{cov}"] = {
                    "mean": s["mean"], "hw95": s["hw95"]}
            for cov in (0.25, 0.5, 0.9):
                s = stats(list(dbp_c[cov] - dbp_c[1.0]))
                p[f"v1_dbp_c{cov}_minus_c1"] = {
                    "mean": s["mean"], "hw95": s["hw95"]}
            for cov in (0.25, 0.5, 0.75):
                s = stats(list(dbp_c[cov] - srp_c[1.0]))
                p[f"v4b_dbp_c{cov}_minus_srp_c1"] = {
                    "mean": s["mean"], "hw95": s["hw95"]}

    md = io.StringIO()
    md.write("# R183 summary: execution-coverage robustness of ABP/DBP\n\n")
    md.write("Source: artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json (R183, "
             "balance_dual_cover / balance4_cover, 300 sf, seeds 42-46, "
             "realloc=False); reference rows: R181 stagger_cover (SRp, "
             "realloc=True) and R173 base_slot0 / R182e / R182 anchors.  "
             "Metric: e2e_success[aos_cqf], mean(95% CI).\n\n")
    for mode, label in (("balance_dual_cover", "DBP"),
                        ("balance4_cover", "ABP")):
        for key in keys:
            for phi in phis:
                rows = out["tables"][key][mode][str(phi)]
                md.write(f"| {label} {key} phi={phi} | cover | e2e mean | "
                         "| | | | |\n")
                md.write("|---|---|---|---|---|---|---|---|\n")
                for cov in covers:
                    r = rows[str(cov)]
                    md.write(f"| c={cov} | {_fmt(r['e2e_mean'])}"
                             f"&plusmn;{_fmt(r['e2e_hw95'])} | | | | | |\n")
                md.write("\n")
    md.write("## Headline verdicts (paired, seeds 42-46, t-95%)\n\n")
    for key in keys:
        for phi in phis:
            v = verdicts.get(key, {}).get(str(phi), {})
            if not v:
                continue
            dbp = v.get("balance_dual_cover", {})
            v4 = v.get("DBP_vs_SRp_partial_execution", {})
            md.write(f"- {key} phi={phi}: "
                     f"DBP capture@c0.5 median "
                     f"{_fmt(dbp.get('V3_capture_median_05'), 2)} "
                     f"(gate>=0.6: {dbp.get('V3_gate_capture_ge_0p6')}); "
                     f"V4a DBP>SRp partial CI excl 0 "
                     f"{v4.get('V4a_025_050_075_ci_excl_0')}; "
                     f"coverage floor c* = "
                     f"{v4.get('V4b_coverage_floor_c_star')} "
                     f"(DBP at c* beats full SRp).\n")
    md.write("\nGates: " + json.dumps(d.get("gates", {}), default=str)
             + "\n")
    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    OUT_MD.write_text(md.getvalue(), encoding="utf-8")
    print(f"wrote {OUT} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
