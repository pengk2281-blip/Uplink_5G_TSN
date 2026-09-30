# -*- coding: utf-8 -*-
"""R180/R173 load-dimension boundary summary + Fig.14 (template B evidence).

Merges the three device-population points on the SAME conserved generator,
same phase controls (base_slot0 / srp / random_base), seeds 42..46 and 300 sf:

  - light (10k devices) and mid (25k): artifacts/legacy_5g/logs/perturb_load_dimension_gate.json (R180)
  - heavy (50k devices): artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173)
    + artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json (R176 boundary points)

Purpose: characterise the *load x periodic-share boundary* of the aligned
collapse (aligned gb slot-0 base vs its own phi=0 anchor) and of the SRp
repair.  Outputs (read-only w.r.t. production code/logs):

  - artifacts/legacy_5g/logs/load_dimension_summary.json   normalized rows + band verdicts
  - artifacts/legacy_5g/logs/load_dimension_summary.md     human-readable tables (markdown)
  - artifacts/legacy_5g/figures/paper_d13/fig14_load_phi_boundary.png

Band definitions (e2e aos_cqf, paired per-seed rel% vs own phi0, t-95% CI):
  no_cliff : CI contains 0 or rel_mean > -5%
  mild     : CI excludes 0 and -10% < rel_mean <= -5%
  collapse : CI excludes 0 and rel_mean <= -10%
phi_star  = smallest phi whose aligned-base band is "collapse".
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import io, json, math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAIN = "aos_cqf"
TCRIT = {4: 2.776, 5: 2.571}
COMMON_PHIS = ["0.25", "0.5", "0.75", "1"]
HEAVY_EXTRA = ["0.375", "0.875"]
COLUMNS = ["base_slot0", "srp", "random_base"]
LOAD_DEV = {"light": 10000, "mid": 25000, "heavy": 50000}
# scenario id in the per-load source files
SC2LOADDIST = {
    "light_beta": ("light", "beta"), "light_poisson": ("light", "poisson"),
    "mid_beta": ("mid", "beta"), "mid_poisson": ("mid", "poisson"),
    "heavy_beta": ("heavy", "beta"), "heavy_poisson": ("heavy", "poisson"),
}
COLORS = {"light": "#1e8449", "mid": "#b9770e", "heavy": "#c0392b"}
COL_LABEL = {"base_slot0": "aligned gb slot-0", "srp": "aligned + SRp",
             "random_base": "random per-device"}
COLOR_COL = {"base_slot0": "#c0392b", "srp": "#2471a3", "random_base": "#1e8449"}


def _load(rel):
    return json.load(io.open(ROOT / rel, encoding="utf-8"))


def ci95(xs):
    n = len(xs)
    m = float(mean(xs))
    s = stdev(xs) if n > 1 else 0.0
    h = TCRIT.get(n - 1, 1.96) * s / math.sqrt(n) if n > 1 else 0.0
    return {"mean": m, "ci95": h, "lo": m - h, "hi": m + h}


def band(rel):
    """rel = {'mean','ci95','lo','hi'}; return band label + phi-star info."""
    m, lo, hi = rel["mean"], rel["lo"], rel["hi"]
    if lo <= 0.0 <= hi or m > -5.0:
        return "no_cliff"
    if m > -10.0:
        return "mild"
    return "collapse"


def e2e_val(c):
    return float(c["e2e_success"][MAIN])


def build_rows():
    r180 = _load("artifacts/legacy_5g/logs/perturb_load_dimension_gate.json")
    r173 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json")
    r176 = _load("artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json")
    heavy_cells = list(r173["cells"]) + list(r176["cells"])
    # per-seed lookup for heavy per-seed pairing
    bykey = {}
    for c in heavy_cells:
        bykey[(c["scenario"], c["col"], float(c["phi"]), c["seed"])] = c

    rows = {}
    for scen, (load, dist) in SC2LOADDIST.items():
        if load == "heavy":
            phis = COMMON_PHIS + HEAVY_EXTRA
        else:
            phis = COMMON_PHIS
        phi0_seeds = {}
        for seed in (42, 43, 44, 45, 46):
            c0 = None
            if load == "heavy":
                c0 = bykey.get((scen, "base_slot0", 0.0, seed))
            else:
                hits = [c for c in r180["cells"] if c["scenario"] == scen
                        and c["col"] == "base_slot0" and abs(c["phi"]) < 1e-9
                        and c["seed"] == seed]
                if hits:
                    c0 = hits[0]
            if c0 is not None:
                phi0_seeds[seed] = e2e_val(c0)
        d = rows.setdefault(load, {}).setdefault(dist, {})
        for phi in phis:
            row = {}
            for col in COLUMNS:
                cs = [c for c in r180["cells"] if load != "heavy" and c["scenario"] == scen
                      and c["col"] == col and abs(c["phi"] - float(phi)) < 1e-9]
                if not cs and load == "heavy":
                    cs = [bykey[(scen, col, float(phi), s)]
                          for s in (42, 43, 44, 45, 46)
                          if (scen, col, float(phi), s) in bykey]
                if not cs:
                    continue
                e2e = ci95([e2e_val(c) for c in cs])
                # per-seed paired rel% vs the same-seed phi0 anchor
                rels = []
                cons = []
                for c in cs:
                    s = c["seed"]
                    if s in phi0_seeds and phi0_seeds[s] != 0.0:
                        rels.append(100.0 * (e2e_val(c) - phi0_seeds[s]) / phi0_seeds[s])
                    c0 = bykey.get((scen, "base_slot0", 0.0, s)) if load == "heavy" else None
                    base_aud = None
                    if load == "heavy":
                        base_aud = c0["audit"]["mean_per_sf"] if c0 else None
                    else:
                        base_aud = next((x["audit"]["mean_per_sf"] for x in r180["cells"]
                                         if x["scenario"] == scen and abs(x["phi"]) < 1e-9
                                         and x["col"] == "base_slot0" and x["seed"] == s), None)
                    if base_aud:
                        cons.append(100.0 * (c["audit"]["mean_per_sf"] - base_aud) / base_aud)
                row[col] = {"e2e": e2e,
                            "rel_phi0_pct": ci95(rels) if rels else None,
                            "conserv_dev_pct": mean(cons) if cons else None}
            d[phi] = row
        # phi0 anchor row
        if phi0_seeds:
            v = list(phi0_seeds.values())
            d["0"] = {"base_slot0": {"e2e": ci95(v), "rel_phi0_pct": None,
                                     "conserv_dev_pct": None}}
    # band verdicts + phi_star per (load, dist)
    verdicts = {}
    for load in ("light", "mid", "heavy"):
        for dist in ("beta", "poisson"):
            d = rows[load][dist]
            found = None
            for phi in COMMON_PHIS:
                rel = d[phi]["base_slot0"].get("rel_phi0_pct")
                if rel is None:
                    continue
                b = band(rel)
                if found is None and b == "collapse":
                    found = phi
            verdicts[(load, dist)] = {
                "phi_star": found,
                "safe_max_phi": None,
            }
    return rows, verdicts


def _fmt_rel(rel):
    if rel is None:
        return "-"
    return "%+.1f%% (±%.1f)" % (rel["mean"], rel["ci95"])


def write_outputs(rows, verdicts):
    out_json = ROOT / "artifacts/legacy_5g/logs" / "load_dimension_summary.json"
    payload = {
        "protocol": {
            "probe": "R180/R173 load-dimension boundary summary (light 10k / mid 25k / heavy 50k)",
            "metric": "e2e_success[aos_cqf], paired rel% vs same-seed phi0 anchor",
            "sf": 300, "seeds": [42, 43, 44, 45, 46],
            "sources": [
                "artifacts/legacy_5g/logs/perturb_load_dimension_gate.json (R180 light/mid)",
                "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173 heavy)",
                "artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json (R176 heavy 0.375/0.875)"],
            "tool": "extensions/legacy_5g/tools/paper_load_dimension_summary.py",
            "bands": "no_cliff / mild / collapse on aligned-base rel% vs phi0 (t-95% CI)"},
        "loads": {k: v for k, v in LOAD_DEV.items()},
        "rows": rows, "phi_star": {f"{k[0]}_{k[1]}": v for k, v in verdicts.items()},
    }
    out_json.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_json)

    # markdown
    md = []
    md.append("# Load-dimension applicability boundary (R180 light/mid + R173 heavy)\n")
    md.append("Metric: aligned gb slot-0 `e2e_success[aos_cqf]` **paired rel% vs the same-seed "
              "phi=0 anchor** (mean ± t-95% CI over seeds 42..46, 300 sf).  "
              "Bands: `no_cliff` (CI contains 0 or mean > −5%), `mild` (≤ −5%, > −10%), "
              "`collapse` (≤ −10%, CI excludes 0).\n")
    md.append("| load | dist | φ=0.25 | φ=0.5 | φ=0.75 | φ=1.0 | φ* (first collapse) |\n")
    md.append("| --- | --- | --- | --- | --- | --- | --- |\n")
    for load in ("light", "mid", "heavy"):
        for dist in ("beta", "poisson"):
            d = rows[load][dist]
            cells = []
            for phi in COMMON_PHIS:
                rel = d[phi]["base_slot0"].get("rel_phi0_pct")
                if rel is None:
                    cells.append("-")
                else:
                    cells.append("%s (%s)" % (_fmt_rel(rel), band(rel)))
            ps = verdicts[(load, dist)]["phi_star"]
            md.append("| %s (%dk) | %s | %s | %s | %s | %s | %s |\n" % (
                load, LOAD_DEV[load] // 1000, dist, *cells, ps if ps else "none"))
    md.append("\n## SRp (aligned + class-stagger + realloc) rel% vs phi0\n")
    md.append("| load | dist | φ=0.25 | φ=0.5 | φ=0.75 | φ=1.0 |\n")
    md.append("| --- | --- | --- | --- | --- | --- |\n")
    for load in ("light", "mid", "heavy"):
        for dist in ("beta", "poisson"):
            d = rows[load][dist]
            cells = [_fmt_rel(d[phi]["srp"].get("rel_phi0_pct")) if "srp" in d[phi] else "-"
                     for phi in COMMON_PHIS]
            md.append("| %s (%dk) | %s | %s | %s | %s | %s |\n" % (
                load, LOAD_DEV[load] // 1000, dist, *cells))
    md.append("\n## Load-conservation audit (5-seed mean per-sf deviation vs same-seed φ0, %)\n")
    md.append("| load | dist | φ=0.25 | φ=0.5 | φ=0.75 | φ=1.0 |\n")
    md.append("| --- | --- | --- | --- | --- | --- |\n")
    for load in ("light", "mid", "heavy"):
        for dist in ("beta", "poisson"):
            d = rows[load][dist]
            cells = []
            for phi in COMMON_PHIS:
                cd = d[phi]["base_slot0"].get("conserv_dev_pct")
                cells.append("%+.1f%%" % cd if cd is not None else "-")
            md.append("| %s (%dk) | %s | %s | %s | %s | %s |\n" % (
                load, LOAD_DEV[load] // 1000, dist, *cells))
    md_out = ROOT / "artifacts/legacy_5g/logs" / "load_dimension_summary.md"
    md_out.write_text("".join(md), encoding="utf-8")
    print("wrote", md_out)


def make_figure(rows, verdicts):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True)
    for ax, dist in zip(axes, ("beta", "poisson")):
        for load in ("light", "mid", "heavy"):
            d = rows[load][dist]
            phis, ys, errs, sphis, sys_, serrs = [], [], [], [], [], []
            for phi in COMMON_PHIS:
                rel = d[phi]["base_slot0"].get("rel_phi0_pct")
                if rel is None:
                    continue
                phis.append(float(phi)); ys.append(rel["mean"]); errs.append(rel["ci95"])
            # heavy extra boundary points
            if load == "heavy":
                for phi in HEAVY_EXTRA:
                    rel = d[phi]["base_slot0"].get("rel_phi0_pct")
                    if rel is None:
                        continue
                    sphis.append(float(phi)); sys_.append(rel["mean"]); serrs.append(rel["ci95"])
            lab = "%s (%dK devices)" % (load, LOAD_DEV[load] // 1000)
            ax.errorbar(phis, ys, yerr=errs, marker="o", capsize=4, lw=1.9, ms=6,
                        color=COLORS[load], label=lab)
            if sphis:
                ax.errorbar(sphis, sys_, yerr=serrs, marker="s", capsize=3,
                            ls=":", lw=1.2, ms=5, color=COLORS[load], alpha=0.85)
            # SRp repair (dashed, light)
            spr = []
            for phi in COMMON_PHIS:
                rel = d[phi].get("srp", {}).get("rel_phi0_pct")
                if rel is not None:
                    spr.append((float(phi), rel["mean"]))
            if spr:
                ax.plot([p for p, _ in spr], [m for _, m in spr], ls="--", lw=1.1,
                        color=COLORS[load], alpha=0.45)
        ax.axhline(0, color="#555555", lw=1.0)
        ax.axhspan(-5, 0, color="#2ecc71", alpha=0.07)
        ax.text(0.02, 0.03, "shaded = ±5% no-cliff band", transform=ax.transAxes,
                fontsize=7.5, color="#444444", va="bottom")
        ax.set_xlabel("periodic share $\\phi$")
        ax.set_title("%s traffic" % dist)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower left")
    axes[0].set_ylabel("aligned gb slot-0 e2e rel% vs own φ=0 anchor")
    for load in ("light", "mid", "heavy"):
        for dist in ("beta", "poisson"):
            ps = verdicts[(load, dist)]["phi_star"]
            if ps:
                pass
    fig.suptitle("Aligned collapse boundary across device population (5 seeds 42..46, 300 sf, "
                 "paired t-95% CI; dashed = aligned + SRp repair; solid = aligned base, "
                 "□ = heavy boundary re-check R176)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_png = ROOT / "artifacts/legacy_5g/figures" / "paper_d13" / "fig14_load_phi_boundary.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png)


def main():
    rows, verdicts = build_rows()
    write_outputs(rows, verdicts)
    make_figure(rows, verdicts)
    print("phi_star:", {f"{k[0]}_{k[1]}": v["phi_star"] for k, v in verdicts.items()})
    for load in ("light", "mid", "heavy"):
        for dist in ("beta", "poisson"):
            d = rows[load][dist]
            line = " | ".join(
                "%s:%s(%s)" % (phi, d[phi]["base_slot0"].get("rel_phi0_pct")
                               and ("%+.1f" % d[phi]["base_slot0"]["rel_phi0_pct"]["mean"]) or "-",
                               d[phi]["base_slot0"].get("rel_phi0_pct") and band(
                                   d[phi]["base_slot0"]["rel_phi0_pct"]) or "-")
                for phi in COMMON_PHIS)
            print(load, dist, "aligned:", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
