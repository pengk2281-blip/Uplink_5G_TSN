"""R182 summary: paired-CI verdicts for the deterministic arrival-balanced
phase (ABP) gate.

Reads artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json (R182 balance4 cells), pairs
same-seed cells against the R173 rows (base_slot0 / srp / random_base, 300 sf,
seeds 42..46) and the R179 det_hi_bal rows, and emits both JSON and a
manuscript-ready Markdown table:

  per scen x phi {0.5, 0.75, 1.0}:
    abp / srp / random_base / base_slot0 / det_hi_bal means(95% CI) on e2e
    aos_cqf plus paired diffs (abp-srp, abp-random, abp-base, abp-det_hi_bal)
  dual-track rows (5G gb vs e2e) for the mechanism narrative:
    ABP contention decodes ~half of det_hi_bal yet e2e >= det_hi_bal at
    phi=1.0 (decode surplus unrewarded / harmful at the TSN bottleneck).

Evidence: artifacts/legacy_5g/logs/arrival_balance_summary.json + .md.  Read-only.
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
PHIS = (0.5, 0.75, 1.0)
MAIN = "aos_cqf"


def _load(rel: str) -> dict:
    return json.load(io.open(ROOT / rel, encoding="utf-8"))


def _ci(xs) -> list:
    n = len(xs)
    m = mean(xs)
    s = stdev(xs) if n > 1 else 0.0
    h = (T95[n - 1] * s / math.sqrt(n)) if n > 1 else 0.0
    return [round(m, 1), round(h, 1)]


def _e2e(cell) -> int:
    return int(cell["e2e_success"][MAIN])


def main() -> int:
    r182 = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json")
    r173 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json")
    r179 = _load("artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json")

    by182 = {(c["scenario"], c["phi"], c["seed"]): c
             for c in r182["cells"]}
    by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
             for c in r173["cells"]}
    by179 = {(c["scenario"], c["phi"], c["seed"], c["mode"]): c
             for c in r179["cells"]}

    rows = {}
    md_lines = [
        "# R182 summary: deterministic arrival-balanced phase (ABP)",
        "",
        "Source: artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json (R182, balance4, 300 sf, "
        "seeds 42-46, budget_constant, realloc=False); reference rows: R173 "
        "(base_slot0/srp/random_base) and R179 (det_hi_bal). Metric: "
        "e2e_success[aos_cqf], mean(95% CI).",
        "",
        "| scen phi | ABP | SRp | random | base_slot0 | det_hi_bal | "
        "ABP-SRp | ABP-random | ABP-det_hi_bal |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sc_key in ("heavy_beta", "heavy_poisson"):
        for phi in PHIS:
            abp = [_e2e(by182[(sc_key, phi, s)]) for s in SEEDS]
            srp = [_e2e(by173[(sc_key, phi, s, "srp")]) for s in SEEDS]
            rnd = [_e2e(by173[(sc_key, phi, s, "random_base")]) for s in SEEDS]
            base = [_e2e(by173[(sc_key, phi, s, "base_slot0")]) for s in SEEDS]
            det = [_e2e(by179[(sc_key, phi, s, "det_hi_bal")]) for s in SEEDS]

            def pd(a, b):
                d = [x - y for x, y in zip(a, b)]
                return _ci(d)

            rows[f"{sc_key}@{phi:g}"] = {
                "abp": _ci(abp), "srp": _ci(srp), "random_base": _ci(rnd),
                "base_slot0": _ci(base), "det_hi_bal": _ci(det),
                "abp_minus_srp": pd(abp, srp),
                "abp_minus_random": pd(abp, rnd),
                "abp_minus_base": pd(abp, base),
                "abp_minus_det_hi_bal": pd(abp, det),
            }
            fmt = lambda v: f"{v[0]:.0f}±{v[1]:.0f}"
            sgn = lambda v: f"{v[0]:+.0f}±{v[1]:.0f}"
            r = rows[f"{sc_key}@{phi:g}"]
            md_lines.append(
                f"| {sc_key} φ={phi:g} | {fmt(r['abp'])} | {fmt(r['srp'])} | "
                f"{fmt(r['random_base'])} | {fmt(r['base_slot0'])} | "
                f"{fmt(r['det_hi_bal'])} | {sgn(r['abp_minus_srp'])} | "
                f"{sgn(r['abp_minus_random'])} | "
                f"{sgn(r['abp_minus_det_hi_bal'])} |")

    # dual-track narrative rows (gb vs e2e) for the mechanism argument
    dual = {}
    for sc_key in ("heavy_beta", "heavy_poisson"):
        for phi in (0.75, 1.0):
            abp_gb = mean(by182[(sc_key, phi, s)]["gb_total_5g"] for s in SEEDS)
            det_gb = mean(by179[(sc_key, phi, s, "det_hi_bal")]
                          ["gb_total_5g"] for s in SEEDS)
            abp_arr = mean(by182[(sc_key, phi, s)]["n_arrivals_tsn"]
                           for s in SEEDS)
            det_arr = mean(by179[(sc_key, phi, s, "det_hi_bal")]
                           ["n_arrivals_tsn"] for s in SEEDS)
            abp_e = rows[f"{sc_key}@{phi:g}"]["abp"]
            det_e = rows[f"{sc_key}@{phi:g}"]["det_hi_bal"]
            dual[f"{sc_key}@{phi:g}"] = {
                "abp_gb_mean": round(abp_gb, 1),
                "det_hi_bal_gb_mean": round(det_gb, 1),
                "gb_ratio_det_over_abp": round(det_gb / abp_gb, 2),
                "abp_arrivals_tsn": round(abp_arr, 1),
                "det_hi_bal_arrivals_tsn": round(det_arr, 1),
                "arrival_ratio_det_over_abp": round(det_arr / abp_arr, 2),
                "abp_e2e": abp_e,
                "det_hi_bal_e2e": det_e,
            }
    md_lines.append("")
    md_lines.append("Dual-track mechanism rows (5G decoded vs TSN arrivals vs e2e):")
    md_lines.append("")
    md_lines.append("| scen phi | ABP gb5g | det gb5g | gb ratio | ABP TSN arr | "
                    "det TSN arr | arr ratio | ABP e2e | det e2e | e2e delta |")
    md_lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in dual.items():
        md_lines.append(
            f"| {k} | {r['abp_gb_mean']:.0f} | {r['det_hi_bal_gb_mean']:.0f} | "
            f"{r['gb_ratio_det_over_abp']:.2f}x | "
            f"{r['abp_arrivals_tsn']:.0f} | {r['det_hi_bal_arrivals_tsn']:.0f} | "
            f"{r['arrival_ratio_det_over_abp']:.2f}x | "
            f"{r['abp_e2e'][0]:.0f}±{r['abp_e2e'][1]:.0f} | "
            f"{r['det_hi_bal_e2e'][0]:.0f}±{r['det_hi_bal_e2e'][1]:.0f} | "
            f"{r['abp_e2e'][0] - r['det_hi_bal_e2e'][0]:+.0f} |")
    md_lines.append("")
    md_lines.append("Pre-registered verdicts (R182 gate meta):")
    for k, v in r182["verdicts"]["meta"].items():
        md_lines.append(f"- {k}: {v}")
    md_lines.append("")
    md_lines.append(f"Generated {datetime.now().isoformat(timespec='seconds')}.")

    out = {
        "protocol": {
            "source": "artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json (R182) vs "
                      "R173/R179 rows",
            "seeds": list(SEEDS), "sf": 300,
            "metric": "e2e_success[aos_cqf], mean(95% CI)",
            "tool": "extensions/legacy_5g/tools/paper_arrival_balance_summary.py",
        },
        "rows": rows,
        "dual_track": dual,
        "meta": r182["verdicts"]["meta"],
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    (ROOT / "artifacts/legacy_5g/logs" / "arrival_balance_summary.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "artifacts/legacy_5g/logs" / "arrival_balance_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
