# -*- coding: utf-8 -*-
"""R182e summary: dual-balanced constructive phase (balance_dual) gate.

Reads artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json (R182e balance_dual cells,
random + residue orderings) and pairs same-seed cells against R173
(srp/random_base), R182 (balance4), R182c (balance_class) and the R182c
residue probe rows; appends the simulation-free structure assertions
(three orderings x per-class/total maxdev) and the population sweep.
Emits JSON + Markdown.

Evidence: artifacts/legacy_5g/logs/arrival_balance_dual_summary.json + .md.  Read-only.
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
    gate = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json")
    r182 = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json")
    r173 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json")
    r182c = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json")
    probe = _load("artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json")

    by182 = {(c["scenario"], c["phi"], c["seed"]): c
             for c in r182["cells"]}
    by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
             for c in r173["cells"]}
    by182c = {(c["scenario"], c["phi"], c["seed"]): c
              for c in r182c["cells"]}
    probe_by = {(c["scenario"], c["phi"], c["phase_mode"], c["seed"]): c
                for c in probe["cells"]}
    bydual = {("random", c["scenario"], c["phi"], c["seed"]): c
              for c in gate["cells"] if c["order"] == "random"}
    bydual_r = {("residue", c["scenario"], c["phi"], c["seed"]): c
                for c in gate["cells"] if c["order"] == "residue"}

    rows = {}
    md = [
        "# R182e summary: dual-balanced constructive phase (balance_dual)",
        "",
        "Source: artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json (R182e, "
        "balance_dual = per-class round-robin + least-loaded residual "
        "greedy, 300 sf, seeds 42-46, budget_constant, realloc=False, "
        "random + residue orderings); reference rows: R173 (srp/random_base), "
        "R182 (balance4), R182c (balance_class) and the R182c residue probe. "
        "Metric: e2e_success[aos_cqf], mean(95% CI).",
        "",
        "Official random ordering | dual-balanced | SRp | random | ABP "
        "(balance4) | balance_class | dual-SRp | dual-random | dual-ABP | "
        "dual-BC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sc_key in ("heavy_beta", "heavy_poisson"):
        for phi in PHIS:
            d = [_e2e(bydual[("random", sc_key, phi, s)]) for s in SEEDS]
            srp = [_e2e(by173[(sc_key, phi, s, "srp")]) for s in SEEDS]
            rnd = [_e2e(by173[(sc_key, phi, s, "random_base")]) for s in SEEDS]
            abp = [_e2e(by182[(sc_key, phi, s)]) for s in SEEDS]
            bc = [_e2e(by182c[(sc_key, phi, s)]) for s in SEEDS]

            def pd(a, b):
                return _ci([x - y for x, y in zip(a, b)])

            rows[f"{sc_key}@{phi:g}"] = {
                "balance_dual": _ci(d), "srp": _ci(srp),
                "random_base": _ci(rnd), "balance4_abp": _ci(abp),
                "balance_class": _ci(bc),
                "dual_minus_srp": pd(d, srp),
                "dual_minus_random": pd(d, rnd),
                "dual_minus_balance4": pd(d, abp),
                "dual_minus_balance_class": pd(d, bc),
            }
            fmt = lambda v: f"{v[0]:.0f}±{v[1]:.0f}"
            sgn = lambda v: f"{v[0]:+.0f}±{v[1]:.0f}"
            r = rows[f"{sc_key}@{phi:g}"]
            md.append(
                f"| {sc_key} φ={phi:g} | {fmt(r['balance_dual'])} | "
                f"{fmt(r['srp'])} | {fmt(r['random_base'])} | "
                f"{fmt(r['balance4_abp'])} | {fmt(r['balance_class'])} | "
                f"{sgn(r['dual_minus_srp'])} | {sgn(r['dual_minus_random'])} | "
                f"{sgn(r['dual_minus_balance4'])} | "
                f"{sgn(r['dual_minus_balance_class'])} |")

    md.append("")
    md.append("Residue ordering (adversarial for the index-mod rule) | "
              "dual-balanced | residue balance4 | residue balance_class | "
              "random ABP | dual-B4 | dual-BC | dual-random |")
    md.append("|---|---|---|---|---|---|---|---|")
    res_rows = {}
    for sc_key in ("heavy_beta", "heavy_poisson"):
        for phi in (0.75, 1.0):
            d = [_e2e(bydual_r[("residue", sc_key, phi, s)]) for s in SEEDS]
            b4r = [_e2e(probe_by[(sc_key, phi, "balance4", s)]) for s in SEEDS]
            bcr = [_e2e(probe_by[(sc_key, phi, "balance_class", s)])
                   for s in SEEDS]
            abp = [_e2e(by182[(sc_key, phi, s)]) for s in SEEDS]

            def pd2(a, b):
                return _ci([x - y for x, y in zip(a, b)])

            key = f"{sc_key}@{phi:g}"
            res_rows[key] = {
                "balance_dual": _ci(d),
                "residue_balance4": _ci(b4r),
                "residue_balance_class": _ci(bcr),
                "random_balance4_abp": _ci(abp),
                "dual_res_minus_b4": pd2(d, b4r),
                "dual_res_minus_bc": pd2(d, bcr),
                "dual_res_minus_random_abp": pd2(d, abp),
            }
            fmt = lambda v: f"{v[0]:.0f}±{v[1]:.0f}"
            sgn = lambda v: f"{v[0]:+.0f}±{v[1]:.0f}"
            r = res_rows[key]
            md.append(
                f"| {key} | {fmt(r['balance_dual'])} | "
                f"{fmt(r['residue_balance4'])} | "
                f"{fmt(r['residue_balance_class'])} | "
                f"{fmt(r['random_balance4_abp'])} | "
                f"{sgn(r['dual_res_minus_b4'])} | "
                f"{sgn(r['dual_res_minus_bc'])} | "
                f"{sgn(r['dual_res_minus_random_abp'])} |")

    md.append("")
    md.append("Structure assertions (no simulation; full periodic "
              "population, per-class per-slot maxdev / total per-slot "
              "maxdev):")
    md.append("")
    md.append("| ordering | mode | p=1 | p=2 | p=5 | total/slot maxdev |")
    md.append("|---|---|---|---|---|---|")
    for row in gate["structure"]["rows"]:
        d_ = row["per_class_maxdev"]
        md.append(
            f"| {row['order']} | {row['mode']} | {d_['1']} | {d_['2']} | "
            f"{d_['5']} | {row['total_maxdev']} |")
    sw = gate["structure"]["population_sweep"]
    md.append("")
    md.append("Population sweep (sizes 1..400 x 20 draws x 3 orderings): "
              f"worst total/slot maxdev = {sw['worst_total_maxdev']}, worst "
              f"per-class maxdev = {sw['worst_per_class_maxdev']}.")
    md.append("")
    md.append("Verdicts (R182e gate meta):")
    for k, v in gate["verdicts"]["meta"].items():
        md.append(f"- {k}: {v}")
    md.append("")
    md.append(f"Generated {datetime.now().isoformat(timespec='seconds')}.")

    out = {
        "protocol": {
            "source": "artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json (R182e) "
                      "vs R173/R182/R182c rows + R182c residue probe",
            "seeds": list(SEEDS), "sf": 300,
            "metric": "e2e_success[aos_cqf], mean(95% CI)",
            "tool": "extensions/legacy_5g/tools/paper_arrival_balance_dual_summary.py",
        },
        "rows": rows,
        "residue_rows": res_rows,
        "structure": gate["structure"],
        "meta": gate["verdicts"]["meta"],
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    (ROOT / "artifacts/legacy_5g/logs" / "arrival_balance_dual_summary.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "artifacts/legacy_5g/logs" / "arrival_balance_dual_summary.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())