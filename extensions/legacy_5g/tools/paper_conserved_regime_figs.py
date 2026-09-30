# -*- coding: utf-8 -*-
"""Conserved-regime figure + paired-CI summary (template B evidence, R173+R176).

Reads artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173, 5 seeds 42..46,
300sf, cols base_slot0/srp/random_base, phi {0,0.25,0.5,0.75,1.0}, 5G+e2e) plus R176 boundary re-check at
phi {0.375,0.875} (same seeds/cols/sf, merged grid {0,0.25,0.375,0.5,0.75,0.875,1.0}).
Outputs:
  - artifacts/legacy_5g/logs/conserved_regime_summary.json  (per scenario/phi col means +-95% CI
    and same-seed paired diffs: srp-base / srp-phi0 / base-phi0 /
    random-srp / random-base, both gb_5g and e2e aos_cqf)
  - artifacts/legacy_5g/figures/paper_d13/fig12_conserved_regime.png  (2x2: scenario x metric;
    series base_slot0/SRp/random_base with 95% CI whiskers)
Read-only w.r.t. production code/logs. PNG is regenerable, not committed.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import io, json, math, sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAIN = "aos_cqf"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = [42, 43, 44, 45, 46]
PHIS = [0.0, 0.25, 0.375, 0.5, 0.75, 0.875, 1.0]
COLORS = {"base_slot0": "#c0392b", "srp": "#2471a3", "random_base": "#1e8449"}
LABELS = {"base_slot0": "aligned worst (slot0)", "srp": "aligned + SRp (stagger+realloc)",
          "random_base": "structure-blind random phase"}


def load_json(p: Path):
    return json.load(io.open(p, encoding="utf-8"))


def ci95(xs):
    n = len(xs)
    m = float(mean(xs))
    s = stdev(xs) if n > 1 else 0.0
    h = T95[n - 1] * s / math.sqrt(n) if n > 1 else 0.0
    return m, h


def _eq(a, b):
    return abs(float(a) - float(b)) < 1e-9


def cell(ms, sc, phi, col, seed):
    hits = [c for c in ms["cells"]
            if c["scenario"] == sc and _eq(c["phi"], phi)
            and c["col"] == col and c["seed"] == seed]
    return hits[0] if hits else None


def main() -> int:
    r173 = load_json(ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json")
    r176 = load_json(ROOT / "artifacts/legacy_5g/logs"
                     / "perturb_static_e2e_gate_boundary_0375_0875.json")
    ms = {"cells": list(r173["cells"]) + list(r176["cells"])}
    scens = ["heavy_beta", "heavy_poisson"]
    phis = PHIS
    cols = ["base_slot0", "srp", "random_base"]
    out = {}
    for sc in scens:
        out[sc] = {}
        for phi in phis:
            row = {}
            for col in cols:
                cs = [c for c in ms["cells"] if c["scenario"] == sc
                      and c["phi"] == phi and c["col"] == col]
                if not cs:
                    continue
                row[col] = {
                    "gb": ci95([c["gb_total_5g"] for c in cs]),
                    "e2e": ci95([c["e2e_success"][MAIN] for c in cs]),
                }
            out[sc][phi] = row
        # same-seed paired diffs vs phi0 anchor and cross-column
        for phi in [0.25, 0.375, 0.5, 0.75, 0.875, 1.0]:
            dif = {}
            for a, b, tag in [
                ("srp", "base_slot0", "srp_minus_base"),
                ("srp", "phi0", "srp_minus_phi0"),
                ("base_slot0", "phi0", "base_minus_phi0"),
                ("random_base", "srp", "random_minus_srp"),
                ("random_base", "base_slot0", "random_minus_base"),
            ]:
                de, dg = [], []
                for seed in SEEDS:
                    ca = cell(ms, sc, 0.0 if a == "phi0" else phi,
                              "base_slot0" if a == "phi0" else a, seed)
                    cb = cell(ms, sc, 0.0 if b == "phi0" else phi,
                              "base_slot0" if b == "phi0" else b, seed)
                    de.append(ca["e2e_success"][MAIN] - cb["e2e_success"][MAIN])
                    dg.append(ca["gb_total_5g"] - cb["gb_total_5g"])
                dif[tag] = {"e2e": ci95(de), "gb": ci95(dg)}
            out[sc][phi]["paired_diffs"] = dif
            p0e = out[sc][0.0]["base_slot0"]["e2e"][0]
            p0g = out[sc][0.0]["base_slot0"]["gb"][0]
            out[sc][phi]["rel_phi0_pct"] = {
                "srp": round(100 * (out[sc][phi]["srp"]["e2e"][0] - p0e) / p0e, 1),
                "base": round(100 * (out[sc][phi]["base_slot0"]["e2e"][0] - p0e) / p0e, 1),
                "random": round(100 * (out[sc][phi]["random_base"]["e2e"][0] - p0e) / p0e, 1),
                "srp_gb": round(100 * (out[sc][phi]["srp"]["gb"][0] - p0g) / p0g, 1),
            }

    # ---- figure 2x2 ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), sharex=False)
    metric_key = {"5G decoded (gb)": "gb", "E2E success (aos_cqf)": "e2e"}
    for ri, sc in enumerate(scens):
        short = "heavy beta" if sc == "heavy_beta" else "heavy poisson"
        for ci_, (mname, mkey) in enumerate(metric_key.items()):
            ax = axes[ri][ci_]
            for col in cols:
                xs = []
                ys = []
                errs = []
                for phi in phis:
                    if col in out[sc][phi]:
                        m, h = out[sc][phi][col][mkey]
                        xs.append(phi)
                        ys.append(m)
                        errs.append(h)
                ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=4,
                            lw=1.8, ms=5, color=COLORS[col],
                            label=LABELS[col])
            ax.axhline(out[sc][0.0]["base_slot0"][mkey][0], ls="--",
                       color="#7f8c8d", lw=1.2)
            ax.text(0.99, 0.015, "dashed = phi0 event-only level",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.5, color="#555555")
            ax.set_xlabel("periodic share $\\phi$")
            ax.set_ylabel("flows / 300 sf")
            ax.set_title(f"{short} - {mname}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best")
    fig.suptitle("Conserved-load regime: aligned worst / aligned+SRp / random phase "
                 "(5 seeds 42..46, 300 sf, 95% CI)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out_png = ROOT / "artifacts/legacy_5g/figures" / "paper_d13" / "fig12_conserved_regime.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    out_json = ROOT / "artifacts/legacy_5g/logs" / "conserved_regime_summary.json"
    out_json.write_text(json.dumps({"protocol": {
        "source": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173) + "
        "artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json (R176)",
        "seeds": SEEDS, "sf": 300, "metric": "gb_total_5g / e2e_success[aos_cqf]",
        "cols": cols, "tool": "extensions/legacy_5g/tools/paper_conserved_regime_figs.py",
        "paired_diffs_seedwise": True}, "summary": out}, indent=1, default=str),
        encoding="utf-8")
    print("wrote", out_json, "and", out_png)
    # concise table for logs
    for sc in scens:
        p0e = out[sc][0.0]["base_slot0"]["e2e"][0]
        print("==", sc, "phi0_e2e %.0f" % p0e)
        for phi in [0.25, 0.375, 0.5, 0.75, 0.875, 1.0]:
            r = out[sc][phi]
            print(" phi %.2f base %.0f srp %.0f rnd %.0f | srp-phi0 %+.0f±%.0f | "
                  "base-phi0 %+.0f±%.0f | srp-base %+.0f±%.0f | rel%% %s" % (
                      phi, r["base_slot0"]["e2e"][0], r["srp"]["e2e"][0],
                      r["random_base"]["e2e"][0],
                      r["paired_diffs"]["srp_minus_phi0"]["e2e"][0],
                      r["paired_diffs"]["srp_minus_phi0"]["e2e"][1],
                      r["paired_diffs"]["base_minus_phi0"]["e2e"][0],
                      r["paired_diffs"]["base_minus_phi0"]["e2e"][1],
                      r["paired_diffs"]["srp_minus_base"]["e2e"][0],
                      r["paired_diffs"]["srp_minus_base"]["e2e"][1],
                      r["rel_phi0_pct"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
