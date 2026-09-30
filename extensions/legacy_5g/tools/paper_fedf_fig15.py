# -*- coding: utf-8 -*-
"""R191 Fig.15 — the two-layer repair and its certified remainder.

Panel (a): working-point waterfall at phi=0.75, 300 sf (per scenario):
collapsed baseline -> + ABP (arrival balance) -> + f-EDF (bridge ordering)
-> certified capacity remainder, summing to the TSN arrival total.
Sources: artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json (R189 S3 factorial) +
artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json (certified remainder = arrivals -
offline optimum on the abp cells).

Panel (b): 1000 sf phi-grid (R191): on-top-of-ABP ordering gain
(G1 - G0 on balance4, mean with 5-seed paired t-95% CI whiskers) and the
certified capacity loss, per scenario and phi — the gain is positive at
every phi while the certificate stays flat, tracking gateway inflow.

Outputs (read-only):
  - artifacts/legacy_5g/figures/paper_d13/fig15_fedf_two_layer.png
  - artifacts/legacy_5g/logs/fedf_fig15_summary.json (plotted values, for traceability)

Numeric tokens of the manuscript are NOT taken from this file; they come
from the R189/R190/R191 gate JSONs directly (standard Sec.15.4 items 9-11).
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
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TCRIT5 = 2.7764451051977934
SCEN = ("heavy_beta", "heavy_poisson")
SCEN_TAG = {"heavy_beta": "Beta", "heavy_poisson": "Poisson"}


def _load(rel):
    return json.load(io.open(ROOT / rel, encoding="utf-8"))


def _hw(vals):
    return TCRIT5 * stdev(vals) / math.sqrt(len(vals))


def main():
    r189 = _load("artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json")
    r190 = _load("artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json")
    r191 = _load("artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json")

    # ---- Panel (a) data: 300 sf phi=0.75 waterfall --------------------
    s3 = {}
    for c in r189["S3"]["cells"]:
        s3.setdefault((c["scenario"], c["label"]), []).append(c)
    cert300 = {}
    for c in r190["cells"]:
        if c["label"] == "abp":
            cert300.setdefault(c["scenario"], []).append(
                c["certified_capacity_loss"])
    waterfall = {}
    for scen in SCEN:
        al = s3[(scen, "aligned")]
        abp = s3[(scen, "abp")]
        g0_al = [c["gw"]["G0_e2e"] for c in al]
        g0_abp = [c["gw"]["G0_e2e"] for c in abp]
        g1_abp = [c["gw"]["G1_e2e"] for c in abp]
        arr = [c["n_arrivals_tsn"] for c in abp]
        waterfall[scen] = {
            "collapsed": mean(g0_al),
            "abp_gain": mean(g0_abp) - mean(g0_al),
            "abp_gain_hw": _hw([a - b for a, b in zip(g0_abp, g0_al)]),
            "edf_gain": mean(g1_abp) - mean(g0_abp),
            "edf_gain_hw": _hw([a - b for a, b in zip(g1_abp, g0_abp)]),
            "certified": mean(arr) - mean(g1_abp),
            "arrivals": mean(arr),
        }

    # ---- Panel (b) data: 1000 sf phi-grid ------------------------------
    grid = {}
    for c in r191["stage_a"]["cells"]:
        grid.setdefault((c["scenario"], float(c["phi"])), []).append(c)
    phi_grid = (0.5, 0.75, 1.0)
    bars = {}
    for scen in SCEN:
        rows = []
        for phi in phi_grid:
            cs = grid[(scen, phi)]
            d = [c["G1_e2e"] - c["G0_e2e"] for c in cs]
            cert = [c["certified_capacity_loss"] for c in cs]
            rows.append({
                "gain": mean(d), "gain_hw": _hw(d),
                "cert": mean(cert),
            })
        bars[scen] = rows

    # ---- Figure --------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # (a) waterfall
    colors = {"collapsed": "#9CA3AF", "abp": "#4B3FE3",
              "edf": "#22A5F7", "cert": "#D3D4DA"}
    x = np.arange(len(SCEN))
    for i, scen in enumerate(SCEN):
        w = waterfall[scen]
        base = w["collapsed"]
        ax1.bar(i, base, color=colors["collapsed"], width=0.55,
                label="collapsed baseline (aligned G0)" if i == 0 else None)
        ax1.bar(i, w["abp_gain"], bottom=base, color=colors["abp"],
                width=0.55,
                label="+ ABP (arrival balance)" if i == 0 else None)
        mid = base + w["abp_gain"]
        ax1.bar(i, w["edf_gain"], bottom=mid, color=colors["edf"],
                width=0.55,
                label="+ f-EDF (bridge ordering)" if i == 0 else None)
        top = mid + w["edf_gain"]
        ax1.bar(i, w["certified"], bottom=top, color=colors["cert"],
                width=0.55, hatch="//", edgecolor="#9CA3AF",
                linewidth=0.5,
                label="certified capacity remainder" if i == 0 else None)
        ax1.text(i, base / 2, "%d" % round(base), ha="center", va="center",
                 fontsize=8, color="white")
        ax1.text(i, base + w["abp_gain"] / 2, "+%d" % round(w["abp_gain"]),
                 ha="center", va="center", fontsize=8, color="white")
        ax1.text(i, mid + w["edf_gain"] / 2, "+%d" % round(w["edf_gain"]),
                 ha="center", va="center", fontsize=8, color="white")
        ax1.text(i, top + w["certified"] / 2, "%d" % round(w["certified"]),
                 ha="center", va="center", fontsize=8, color="#52525B")
        ax1.text(i, w["arrivals"] + 90, "%d arrivals" % round(w["arrivals"]),
                 ha="center", va="center", fontsize=8, color="#52525B",
                 rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SCEN_TAG[s] for s in SCEN])
    ax1.set_ylabel("e2e success flows / 300 sf (phi = 0.75)")
    ax1.set_title("(a) Two-layer repair waterfall (300 sf)", fontsize=10)
    ax1.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    ax1.set_ylim(0, max(w["arrivals"] for w in waterfall.values()) * 1.14)

    # (b) 1000 sf phi grid
    wid = 0.19
    gain_color = {"heavy_beta": "#22A5F7", "heavy_poisson": "#6F6FFF"}
    for j, scen in enumerate(SCEN):
        offs = (-2.5 * wid + j * 2 * wid, -1.5 * wid + j * 2 * wid)
        xs = np.arange(len(phi_grid))
        g = [r["gain"] for r in bars[scen]]
        gh = [r["gain_hw"] for r in bars[scen]]
        ct = [r["cert"] for r in bars[scen]]
        ax2.bar(xs + offs[0], g, width=wid, color=gain_color[scen],
                label="f-EDF gain on ABP (%s)" % SCEN_TAG[scen],
                yerr=gh, capsize=2.5, error_kw={"linewidth": 0.9})
        ax2.bar(xs + offs[1], ct, width=wid, color="#D3D4DA",
                hatch="//", edgecolor="#9CA3AF", linewidth=0.5,
                label="certified loss (%s)" % SCEN_TAG[scen])
    ax2.set_xticks(np.arange(len(phi_grid)))
    ax2.set_xticklabels(["phi=0.5", "phi=0.75", "phi=1.0"])
    ax2.set_ylabel("flows / 1000 sf")
    ax2.set_title("(b) Stacking across the phi grid (1000 sf)", fontsize=10)
    ax2.legend(fontsize=7.5, ncol=2, loc="upper right", framealpha=0.9)
    ax2.set_ylim(0, 6500)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)

    fig.tight_layout()
    out = ROOT / "artifacts/legacy_5g/figures" / "paper_d13" / "fig15_fedf_two_layer.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("saved:", out)

    summary = {
        "panel_a_waterfall_300sf_phi075": waterfall,
        "panel_b_1000sf_phi_grid": {
            "%s@%s" % (scen, phi): row
            for scen in SCEN for phi, row in zip(phi_grid, bars[scen])},
        "sources": {
            "R189": "artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json",
            "R190": "artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json",
            "R191": "artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json",
        },
    }
    spath = ROOT / "artifacts/legacy_5g/logs" / "fedf_fig15_summary.json"
    spath.write_text(json.dumps(summary, indent=1, default=str),
                     encoding="utf-8")
    print("summary:", spath)


if __name__ == "__main__":
    main()
