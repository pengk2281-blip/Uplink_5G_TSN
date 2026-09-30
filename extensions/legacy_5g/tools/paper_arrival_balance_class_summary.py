# -*- coding: utf-8 -*-
"""R182c summary: per-class arrival-balanced phase (balance_class) gate.

Reads artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json (R182c balance_class
cells) and pairs same-seed cells against R173 (srp/random_base) and R182
(balance4) rows; appends the simulation-free structure assertions (three
orderings x per-class maxdev) and the residue-ordering e2e probe rows
(artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json).  Emits JSON + Markdown.

Evidence: artifacts/legacy_5g/logs/arrival_balance_class_summary.json + .md.  Read-only.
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
    r182c = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json")
    r182 = _load("artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json")
    r173 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json")
    probe = _load("artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json")

    by182c = {(c["scenario"], c["phi"], c["seed"]): c
              for c in r182c["cells"]}
    by182 = {(c["scenario"], c["phi"], c["seed"]): c
             for c in r182["cells"]}
    by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
             for c in r173["cells"]}

    rows = {}
    md_lines = [
        "# R182c summary: per-class arrival-balanced phase (balance_class)",
        "",
        "Source: artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json (R182c, "
        "balance_class = in-class-rank round-robin, 300 sf, seeds 42-46, "
        "budget_constant, realloc=False); reference rows: R173 "
        "(srp/random_base) and R182 (balance4). Metric: "
        "e2e_success[aos_cqf], mean(95% CI).",
        "",
        "| scen phi | balance_class | SRp | random | balance4(ABP) | "
        "BC-SRp | BC-random | BC-ABP |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sc_key in ("heavy_beta", "heavy_poisson"):
        for phi in PHIS:
            bc = [_e2e(by182c[(sc_key, phi, s)]) for s in SEEDS]
            srp = [_e2e(by173[(sc_key, phi, s, "srp")]) for s in SEEDS]
            rnd = [_e2e(by173[(sc_key, phi, s, "random_base")]) for s in SEEDS]
            abp = [_e2e(by182[(sc_key, phi, s)]) for s in SEEDS]

            def pd(a, b):
                return _ci([x - y for x, y in zip(a, b)])

            rows[f"{sc_key}@{phi:g}"] = {
                "balance_class": _ci(bc), "srp": _ci(srp),
                "random_base": _ci(rnd), "balance4_abp": _ci(abp),
                "bc_minus_srp": pd(bc, srp),
                "bc_minus_random": pd(bc, rnd),
                "bc_minus_balance4": pd(bc, abp),
            }
            fmt = lambda v: f"{v[0]:.0f}±{v[1]:.0f}"
            sgn = lambda v: f"{v[0]:+.0f}±{v[1]:.0f}"
            r = rows[f"{sc_key}@{phi:g}"]
            md_lines.append(
                f"| {sc_key} φ={phi:g} | {fmt(r['balance_class'])} | "
                f"{fmt(r['srp'])} | {fmt(r['random_base'])} | "
                f"{fmt(r['balance4_abp'])} | {sgn(r['bc_minus_srp'])} | "
                f"{sgn(r['bc_minus_random'])} | {sgn(r['bc_minus_balance4'])} |")

    md_lines.append("")
    md_lines.append("Structure assertions (S1, no simulation; full periodic "
                    "population, per-class per-slot maxdev):")
    md_lines.append("")
    md_lines.append("| ordering | mode | p=1 | p=2 | p=5 | total/slot maxdev |")
    md_lines.append("|---|---|---|---|---|---|")
    for row in r182c["structure"]["rows"]:
        d = row["per_class_maxdev"]
        md_lines.append(
            f"| {row['order']} | {row['mode']} | {d['1']} | {d['2']} | "
            f"{d['5']} | {row['total_maxdev']} |")
    md_lines.append("")
    md_lines.append("Residue-ordering e2e probe (R182c, adversarial numbering, "
                    "paired 5-seed):")
    md_lines.append("")
    md_lines.append("| cell | residue balance4 | residue balance_class | "
                    "random ABP | P1 BC-B4 | P2 BC-order-invariance |")
    md_lines.append("|---|---|---|---|---|---|")
    for k, v in probe["verdicts"].items():
        if k == "meta":
            continue
        fmt = lambda x: f"{x[0]:.0f}±{x[1]:.0f}"
        sgn = lambda x: f"{x[0]:+.0f}±{x[1]:.0f}"
        md_lines.append(
            f"| {k} | {fmt(v['residue_balance4'])} | "
            f"{fmt(v['residue_balance_class'])} | "
            f"{fmt(v['random_balance4_abp'])} | "
            f"{sgn(v['p1_residue_bc_minus_b4'])} | "
            f"{sgn(v['p2_residue_bc_minus_random_bc'])} |")
    md_lines.append("")
    md_lines.append("Verdicts (R182c gate meta):")
    for k, v in r182c["verdicts"]["meta"].items():
        md_lines.append(f"- {k}: {v}")
    md_lines.append("")
    md_lines.append("Ordering probe meta:")
    for k, v in probe.get("verdicts", {}).get("meta", {}).items():
        md_lines.append(f"- {k}: {v}")
    md_lines.append("")
    md_lines.append(f"Generated {datetime.now().isoformat(timespec='seconds')}.")

    out = {
        "protocol": {
            "source": "artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json (R182c) "
                      "vs R173/R182 rows; artifacts/legacy_5g/logs/perturb_arrival_ordering_probe"
                      ".json",
            "seeds": list(SEEDS), "sf": 300,
            "metric": "e2e_success[aos_cqf], mean(95% CI)",
            "tool": "extensions/legacy_5g/tools/paper_arrival_balance_class_summary.py",
        },
        "rows": rows,
        "structure": r182c["structure"],
        "ordering_probe": probe.get("verdicts", {}),
        "meta": r182c["verdicts"]["meta"],
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    (ROOT / "artifacts/legacy_5g/logs" / "arrival_balance_class_summary.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "artifacts/legacy_5g/logs" / "arrival_balance_class_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
