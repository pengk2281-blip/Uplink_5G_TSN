"""D13 paper figures (paper_draft_outline_d13.md §4): read logs JSON -> PNG.

Figures (English labels, Agg backend; no production file touched):
  fig1_disturbance_map.png  3-panel disturbance map: occlusion (R154) / mixed phi
                            (R155) / load scale (R142) -> degradation or compression
  fig2a_e2e_ratio.png       B-blockage (R154): e2e success ratio vs occlusion dB
  fig2b_gb_gf_rate.png      B-blockage: GB tx success rate + GF success rate
  fig3_phi_mismatch.png     mixed traffic (R155/R156): successful flows vs phi
  fig4_mechanism_matrix.png D5 2^3 lever scan (R157): gb vs stagger/realloc/partition
  fig5_d6_recovery.png      D6 retrain (R158): recovery vs control + SRp ceiling
  fig6_d7b_combo.png        E4 phi=0.75 columns (R159): D7-B over mechanism/policy
  fig7_phi_regime.png       E4 phi matrix (R162): columns vs phi with regime band
  fig8_verify_anchors.png   E6 verify anchors (R163): repro vs paper target
  fig9_neg_results.png      E5 chase alpha sweep + qual gating (R165/R166) FAIL
  fig11_e2e_dual_track.png  R168: 5G vs e2e dual track + increment retention

Usage: python extensions/legacy_5g/tools/paper_d13_figures.py [--out artifacts/legacy_5g/figures/paper_d13] [--figs 1,4,5,6,8,9,11]
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import json
from pathlib import Path

import numpy as np  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "artifacts/legacy_5g/logs"
OUT_DIR = ROOT / "artifacts/legacy_5g/figures" / "paper_d13"

SCENARIOS = [("light", "beta"), ("light", "poisson"),
             ("heavy", "beta"), ("heavy", "poisson")]
SCN_TITLES = {
    ("light", "beta"): "Light / Beta", ("light", "poisson"): "Light / Poisson",
    ("heavy", "beta"): "Heavy / Beta", ("heavy", "poisson"): "Heavy / Poisson",
}
DB_GRID = [0.0, 3.0, 6.0, 9.0, 12.0]
PHI_C = ["0.0", "0.25", "0.5", "0.75", "1.0"]


def _load(name: str):
    return json.loads((LOGS / name).read_text(encoding="utf-8"))


def fig2a_occlusion(block: dict, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (scn, dist) in zip(axes.flat, SCENARIOS):
        key = f"{scn}_{dist}"
        dbs, gb_r, mcg_r = [], [], []
        for db in DB_GRID:
            c = block[key][str(db)]
            ft = c["flow_total"]
            dbs.append(db)
            gb_r.append(c["gb_total"] / ft if ft else 0)
            mcg_r.append(c["mcg_total"] / ft if ft else 0)
        ax.plot(dbs, gb_r, "o-", label="GB-enhanced MCG (proposed)")
        ax.plot(dbs, mcg_r, "s--", label="MCG no-GB")
        ax.set_title(SCN_TITLES[(scn, dist)])
        ax.grid(alpha=0.3)
        ax.set_xlabel("Extra blockage (dB)")
        ax.set_ylabel("e2e success ratio")
        if (scn, dist) == ("light", "beta"):
            ax.legend(fontsize=8)
    fig.suptitle("Industrial blockage: e2e success collapse (R154)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "fig2a_e2e_ratio.png", dpi=200)
    plt.close(fig)


def fig2b_gb_gf_rate(block: dict, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (scn, dist) in zip(axes.flat, SCENARIOS):
        key = f"{scn}_{dist}"
        dbs, gb_rate, gf_rate = [], [], []
        for db in DB_GRID:
            d = block[key][str(db)]["diag"]
            dbs.append(db)
            att = d.get("gb_attempted", 0)
            gb_rate.append(d["gb_success"] / att if att else 0)
            gf_tot = d.get("gf_success", 0) + d.get("gf_failed", 0)
            gf_rate.append(d["gf_success"] / gf_tot if gf_tot else 0)
        ax.plot(dbs, gb_rate, "o-", label="GB tx success rate")
        ax.plot(dbs, gf_rate, "s--", label="GF success rate")
        ax.set_title(SCN_TITLES[(scn, dist)])
        ax.grid(alpha=0.3)
        ax.set_xlabel("Extra blockage (dB)")
        ax.set_ylabel("decode success rate")
        if (scn, dist) == ("light", "beta"):
            ax.legend(fontsize=8)
    fig.suptitle("Blockage: GB 40%->11% cliff (heavy) vs GF SINR-failure mass (R154)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "fig2b_gb_gf_rate.png", dpi=200)
    plt.close(fig)


def fig3_phi_mismatch(cm: dict, ca: dict, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (scn, dist) in zip(axes.flat, SCENARIOS):
        key = f"{scn}_{dist}"
        phis = sorted(cm[key], key=float)
        static = [cm[key][p]["gb_total"] for p in phis]
        ax.plot([float(p) for p in phis], static, "o-",
                label="static (fixed MCG config)")
        if key in ca:
            agent = [ca[key][p]["gb_total"] for p in phis if p in ca[key]]
            aph = [float(p) for p in phis if p in ca[key]]
            ax.plot(aph, agent, "s--", label="production CMA-PPO agent")
        ax.set_title(SCN_TITLES[(scn, dist)])
        ax.grid(alpha=0.3)
        ax.set_xlabel("Periodic-traffic ratio phi")
        ax.set_ylabel("successful flows (GB-enhanced)")
        if (scn, dist) == ("light", "beta"):
            ax.legend(fontsize=8)
    fig.suptitle("Mixed periodic + event traffic: mismatch grows with phi (R155/R156)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "fig3_phi_mismatch.png", dpi=200)
    plt.close(fig)


def fig7_phi_regime(e4: dict, out: Path):
    phis = [float(p) for p in e4["protocol"]["phis"]]
    cols = ["static_base", "static_srp", "d6_agent", "d7b_agent",
            "ctrl_agent", "ctrl_stg_agent"]
    labels = {
        "static_base": "Static baseline (levers off)",
        "static_srp": "SRp mechanism ceiling (D5)",
        "d6_agent": "D6 feature agent",
        "d7b_agent": "D7-B stagger + feature agent (mainline)",
        "ctrl_agent": "Control: production agent",
        "ctrl_stg_agent": "Control: production agent + stagger",
    }
    styles = {
        "static_base": ("tab:gray", "s--"), "static_srp": ("tab:purple", "s--"),
        "d6_agent": ("tab:blue", "x-"), "d7b_agent": ("tab:red", "o-"),
        "ctrl_agent": ("tab:green", "^:"), "ctrl_stg_agent": ("tab:orange", "v:"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
    for ax, scenario in enumerate(("heavy_beta", "heavy_poisson")):
        ax = axes[ax]
        rows = e4["rows"][scenario]
        for col in cols:
            ys = []
            for row in rows:
                v = row[col]
                ys.append(v if isinstance(v, (int, float)) else v["gb_mean"])
            c, mk = styles[col]
            ax.plot(phis, ys, mk, color=c, label=labels[col], markersize=5)
        # regime band where D7-B >= SRp (from R162 verdicts)
        ge_phis = e4["verdicts"][scenario].get("c4_d7b_ge_srp_phis", [])
        if ge_phis:
            lo, hi = min(ge_phis), max(ge_phis)
            ax.axvspan(lo, hi, color="tab:red", alpha=0.10)
            ax.text(0.5 * (lo + hi), ax.get_ylim()[1] * 0.98,
                    "D7-B >= SRp regime", ha="center", fontsize=8, color="tab:red")
        ax.set_title("Heavy Beta" if scenario == "heavy_beta" else "Heavy Poisson")
        ax.set_xlabel("Periodic-traffic ratio phi")
        ax.set_ylabel("successful flows (GB-enhanced)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("E4 phi matrix: regime boundary of the structure-aware scheme (R162)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig7_phi_regime.png", dpi=200)
    plt.close(fig)




# =====================================================================
# D13b additions (R168 data): Fig.1 / Fig.4 / Fig.5 / Fig.6 / Fig.8 /
# Fig.9 / Fig.11
# =====================================================================

def _sum_discard_by_stage(disc_agg: dict) -> dict:
    """disc_agg = {stage: {gs: {band: n}}} -> {stage: total}."""
    out = {}
    for stage, gs_map in (disc_agg or {}).items():
        out[stage] = out.get(stage, 0.0) + sum(
            sum(bm.values()) for bm in gs_map.values())
    return out


def fig1_disturbance_map(block: dict, cm: dict, r142_scales: list, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) occlusion cliff (heavy scenarios, e2e ratio vs extra dB)
    ax = axes[0]
    for scn, title in (("heavy_beta", "Heavy / Beta"),
                       ("heavy_poisson", "Heavy / Poisson")):
        dbs, gb_r = [], []
        for db in DB_GRID:
            c = block[scn][str(db)]
            ft = c["flow_total"]
            dbs.append(db)
            gb_r.append(c["gb_total"] / ft if ft else 0)
        ax.plot(dbs, gb_r, "o-", label=title)
    ax.set_title("(a) Industrial blockage:\nGB e2e ratio collapses (R154)")
    ax.set_xlabel("Extra blockage (dB)"); ax.set_ylabel("e2e success ratio")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    # (b) mixed traffic mismatch (heavy gb vs phi, static track)
    ax = axes[1]
    for scn, title in (("heavy_beta", "Heavy / Beta"),
                       ("heavy_poisson", "Heavy / Poisson")):
        phis = sorted(cm[scn], key=float)
        ax.plot([float(p) for p in phis],
                [cm[scn][p]["gb_total"] for p in phis], "o-", label=title)
    ax.axhline(5409, color="tab:gray", ls=":", lw=1)
    ax.set_title("(b) Mixed periodic+event traffic:\ndrop grows with phi (R155)")
    ax.set_xlabel("Periodic ratio phi"); ax.set_ylabel("successful flows (GB)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    # (c) load scale: 5G GB gain vs e2e gain (poisson heavy, R142)
    ax = axes[2]
    rows = []
    for f in r142_scales:
        d = json.loads(f.read_text(encoding="utf-8"))
        e = d['results']["poisson_heavy"]
        sched = e["e2e"]["aos_cqf"]
        rows.append((e["gb_scale"], e["imp_5g_pct"],
                     sched["imp_e2e_pct"]))
    rows.sort()
    xs = [r[0] for r in rows]
    ax.plot(xs, [r[1] for r in rows], "o-", label="5G GB gain vs MCG")
    ax.plot(xs, [r[2] for r in rows], "s--", label="E2E GB gain vs MCG")
    ax.fill_between([min(xs), max(xs)], 6, 12, color="tab:red", alpha=0.08)
    ax.text(0.55, 9.0, "paper-implied\nretention zone", fontsize=8,
            color="tab:red")
    ax.set_title("(c) Load scale: 5G gain compresses\nin the TSN funnel (R142)")
    ax.set_xlabel("Load scale (x production)"); ax.set_ylabel("GB increment (%)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Three perturbations break or compress the paper scheme "
                 "(R153-R156, R142)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig1_disturbance_map.png", dpi=200)
    plt.close(fig)


def fig4_mechanism_matrix(d5: dict, out: Path):
    keys = ["srp", "srP", "sRp", "sRP", "Srp", "SrP", "SRp", "SRP"]
    labels = {"srp": "none", "srP": "P", "sRp": "R", "sRP": "R+P",
              "Srp": "S", "SrP": "S+P", "SRp": "S+R", "SRP": "S+R+P"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, scn in enumerate(("heavy_beta", "heavy_poisson")):
        ax = axes[ax]
        cells = d5["cells"][scn]
        gbs = [cells[k]["gb_total"] for k in keys]
        recs = [cells[k].get("recovery_pct") for k in keys]
        colors = []
        for k in keys:
            if k == "SRp":
                colors.append("tab:red")
            elif "S" in k and "R" in k:
                colors.append("tab:orange")
            elif "S" in k:
                colors.append("tab:green")
            elif "R" in k:
                colors.append("tab:blue")
            else:
                colors.append("tab:gray")
        bars = ax.bar(range(len(keys)), gbs, color=colors)
        for i, (k, rec) in enumerate(zip(keys, recs)):
            ax.annotate(f"{rec:.0f}%", (i, gbs[i] + 60),
                        ha="center", fontsize=7)
        ax.axhline(d5["protocol"]["r155_loss_basis"][scn], color="k",
                   ls=":", lw=1.2)
        ax.text(7, d5["protocol"]["r155_loss_basis"][scn] + 60,
                "phi=0 (event only)", fontsize=7, ha="right")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([labels[k] for k in keys], fontsize=8)
        ax.set_title("Heavy Beta" if scn == "heavy_beta" else "Heavy Poisson")
        ax.set_xlabel("Lever combination  (S=stagger, R=realloc, P=partition)")
        ax.grid(axis="y", alpha=0.3)
        if scn == "heavy_beta":
            ax.set_ylabel("successful flows (GB, 300 sf)")
    axes[0].bar(range(len(keys)), [0] * len(keys),
                color=[colors[6]], label="SRp = stagger+realloc (best)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Static mechanism matrix: recovery to phi=0 level (R157/D5)",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig4_mechanism_matrix.png", dpi=200)
    plt.close(fig)


def fig5_d6_recovery(d6: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, scn in enumerate(("heavy_beta", "heavy_poisson")):
        ax = axes[ax]
        m = d6['models'][scn]
        names = ["Production\nagent (ctrl)", "Feature agent\n(D6 retrain)",
                 "Static SRp\nceiling (D5)"]
        vals = [m["ctrl_recovery_pct"], m["d6_recovery_pct"],
                d6["protocol"]["d5_srp_static_gb"][scn]]
        base = d6["protocol"]["r155_base"][scn]
        phi0 = d6["protocol"]["r155_phi0"][scn]
        vals[2] = (vals[2] - base) / (phi0 - base) * 100.0
        colors = ["tab:green", "tab:blue", "tab:red"]
        ax.bar(names, vals, color=colors)
        ax.axhline(50, color="k", ls=":", lw=1)
        ax.text(2.4, 52, "half-mechanism\nthreshold (D6)", fontsize=7,
                ha="right")
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.1f}%", (i, v + 2), ha="center", fontsize=8)
        ax.set_title("Heavy Beta" if scn == "heavy_beta" else "Heavy Poisson")
        ax.set_ylabel("recovery of phi=0.75 loss (%)")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Structure-aware retraining recovers loss (R158/D6)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig5_d6_recovery.png", dpi=200)
    plt.close(fig)


def fig6_d7b_combo(e4: dict, out: Path):
    cols = ["static_base", "ctrl_agent", "d6_agent", "ctrl_stg_agent",
            "static_srp", "d7b_agent"]
    labels = {"static_base": "Static base", "ctrl_agent": "Production agent",
              "d6_agent": "D6 feature", "ctrl_stg_agent": "Mechanism (stg)",
              "static_srp": "SRp ceiling (D5)", "d7b_agent": "D7-B mainline"}
    colors = {"static_base": "tab:gray", "ctrl_agent": "tab:green",
              "d6_agent": "tab:blue", "ctrl_stg_agent": "tab:orange",
              "static_srp": "tab:purple", "d7b_agent": "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, scn in enumerate(("heavy_beta", "heavy_poisson")):
        ax = axes[ax]
        rows = e4["rows"][scn]
        r075 = next(r for r in rows if abs(r["phi"] - 0.75) < 1e-9)
        ys, names, cs = [], [], []
        for col in cols:
            v = r075[col]
            ys.append(v if isinstance(v, (int, float)) else v["gb_mean"])
            names.append(labels[col]); cs.append(colors[col])
        bars = ax.bar(range(len(ys)), ys, color=cs)
        phi0 = {"heavy_beta": 5409, "heavy_poisson": 7231}[scn]
        ax.axhline(phi0, color="k", ls=":", lw=1.2)
        ax.text(0.05, phi0 + 60, f"phi=0 level {phi0}", fontsize=8)
        for i, y in enumerate(ys):
            ax.annotate(f"{y:.0f}", (i, y + 40), ha="center", fontsize=8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, fontsize=8)
        ax.set_title("Heavy Beta" if scn == "heavy_beta" else "Heavy Poisson")
        ax.set_ylabel("successful flows (GB, phi=0.75, 300sf x 3r)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("D7-B = stagger mechanism + periodic-feature policy "
                 "exceeds static SRp ceiling (R159)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig6_d7b_combo.png", dpi=200)
    plt.close(fig)


def fig8_verify_anchors(e6: dict, out: Path):
    order = ["beta_light", "beta_heavy", "poisson_light", "poisson_heavy"]
    titles = ["Beta / Light", "Beta / Heavy", "Poisson / Light",
              "Poisson / Heavy"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(order))
    w = 0.36
    vals = [e6["anchors"][k]["value"] for k in order]
    tgts = [e6["anchors"][k]["target"] for k in order]
    status = [e6["anchors"][k]["status_vs_paper"] for k in order]
    b1 = ax.bar(x - w / 2, vals, w, color="tab:blue", label="This repro")
    b2 = ax.bar(x + w / 2, tgts, w, color="tab:gray", label="Paper (digitized)")
    for i, (v, t, st) in enumerate(zip(vals, tgts, status)):
        dv = v - t
        col = "tab:green" if st == "PASS" else "tab:red"
        ax.annotate(f"{v:.2f}", (x[i] - w / 2, v + 1), ha="center",
                    fontsize=8)
        ax.annotate(f"{t:.2f}", (x[i] + w / 2, t + 1), ha="center",
                    fontsize=8)
        ax.annotate(f"{dv:+.2f} pp\n[{st}]", (x[i], max(v, t) + 8),
                    ha="center", fontsize=8, color=col)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(titles)
    ax.set_ylabel("GB-over-MCG gain (%)")
    ax.set_title("Verify anchors vs paper: 3 PASS + PoH WARN +7.16pp (R163/E6)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig8_verify_anchors.png", dpi=200)
    plt.close(fig)


def fig9_neg_results(alpha: dict, qual: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    keys = sorted([k for k in alpha["summary"] if k.startswith("alpha_")],
                  key=lambda k: float(k.split("_", 1)[1]))
    grid = [float(k.split("_", 1)[1]) for k in keys]
    ratios = [alpha["summary"][k]["ratio_12dB"] for k in keys]
    pps = [alpha["summary"][k]["pp_delta_0dB"] for k in keys]
    ax.plot(grid, ratios, "o-", color="tab:blue", label="12 dB recovery ratio")
    ax.axhline(2.0, color="tab:blue", ls=":", lw=1)
    ax.text(0.3, 2.03, "H1 threshold 2x", fontsize=8, color="tab:blue")
    ax.set_xlabel("chase combining alpha"); ax.set_ylabel("12 dB ratio")
    ax.set_ylim(0.8, 2.3)
    ax2 = ax.twinx()
    ax2.plot(grid, pps, "s--", color="tab:red", label="0 dB overreach (pp)")
    ax2.axhline(1.0, color="tab:red", ls=":", lw=1)
    ax2.set_ylabel("0 dB overreach (pp)"); ax2.set_ylim(0, 18)
    ax.set_title("(a) Chase alpha sweep: no alpha meets H1/H2 (R165)")
    ax.grid(alpha=0.3)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="center left")
    ax = axes[1]
    scns = ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]
    rel = [qual["recovery_12dB"][s]["rel_gain"] * 100.0 for s in scns]
    over = [qual["overreach_0dB"][s]["rel_change"] * 100.0 for s in scns]
    x = np.arange(len(scns)); w = 0.36
    ax.bar(x - w / 2, rel, w, label="12 dB recovery gain (all vs co)", color="tab:blue")
    ax.bar(x + w / 2, over, w, label="0 dB overreach (all vs co)", color="tab:red")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(1.0, color="tab:red", ls=":", lw=1)
    ax.text(0, 1.3, "overreach budget 1%", fontsize=7, color="tab:red")
    ax.set_xticks(x); ax.set_xticklabels(scns, rotation=15, fontsize=8)
    ax.set_ylabel("relative change (%)")
    ax.set_title("(b) Qual gate filter=all: recovery ~0, overreach 2-7% (R166)")
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Blockage-robustness fixes FAIL under pre-registered gates "
                 "(E5/R165-R166)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig9_neg_results.png", dpi=200)
    plt.close(fig)


def fig11_e2e_dual_track(e2e168: dict, out: Path):
    """5G vs e2e (aos) dual track for the mainline verdict (R168).

    Panel (a): heavy_beta phi=0.75 funnel - where the 5G successes go.
    Panel (b): mainline increment retention over the 4 working points.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    scn = "heavy_beta"
    cells = ["ctrl@0.75", "ctrl_stg@0.75", "d7b@0.75"]
    short = ["Production", "Mechanism", "D7-B mainline"]
    colors = {"ctrl@0.75": "tab:green", "ctrl_stg@0.75": "tab:orange",
              "d7b@0.75": "tab:red"}
    bottom = np.zeros(len(cells))
    succ = []
    for i, c in enumerate(cells):
        row = e2e168['results'][scn][c]
        gb = row["gb_5g_mean"]
        e2e_v = row["e2e_aos_mean"]
        disc = _sum_discard_by_stage(row.get("aos_discard_agg_mean", {}))
        stale = disc.get("stale", 0.0)
        cap = disc.get("cap", 0.0) + disc.get("aos_gate", 0.0)
        succ.append(e2e_v)
        ax.bar(i, e2e_v, 0.6, color=colors[c], label=short[i] if i == 0 else None)
        ax.bar(i, stale, 0.6, bottom=e2e_v, color="tab:gray",
               hatch="//", label="stale (deadline) drop" if i == 0 else None)
        ax.bar(i, max(0.0, gb - e2e_v - stale - cap), 0.6,
               bottom=e2e_v + stale, color="tab:gray", alpha=0.4,
               label="other drop" if i == 0 else None)
        ax.annotate(f"t={row['t_aos']:.2f}", (i, gb + 30), ha="center",
                    fontsize=8)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("flows per 300 sf (GB scheme)")
    ax.set_title("(a) heavy_beta @ phi=0.75: 5G success -> TSN funnel (R168)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    # working points: mainline vs production e2e increments
    groups = []
    for scn2, phi, col_a, col_b in (
            ("heavy_beta", 0.75, "d7b", "ctrl"),
            ("heavy_poisson", 0.75, "d7b", "ctrl"),
            ("heavy_beta", 0.5, "d7b50", "ctrl"),
            ("heavy_poisson", 0.5, "d7b50", "ctrl")):
        ra = e2e168['results'][scn2][f"{col_a}@{phi}"]
        rb = e2e168['results'][scn2][f"{col_b}@{phi}"]
        inc5 = (ra["gb_5g_mean"] - rb["gb_5g_mean"]) / rb["gb_5g_mean"] * 100
        ince = (ra["e2e_aos_mean"] - rb["e2e_aos_mean"]) / rb["e2e_aos_mean"] * 100
        groups.append((scn2, phi, inc5, ince))
    x = np.arange(len(groups)); w = 0.34
    g5 = [g[2] for g in groups]
    ge = [g[3] for g in groups]
    ax.bar(x - w / 2, g5, w, color="tab:blue", label="5G-side increment")
    ax.bar(x + w / 2, ge, w, color="tab:red", label="E2E increment (aos)")
    for i, g in enumerate(groups):
        ret = ge[i] / g5[i] * 100 if g5[i] else float("nan")
        ax.annotate(f"ret {ret:.0f}%", (x[i], max(g5[i], ge[i]) + 2),
                    ha="center", fontsize=8)
    prod_e2e = {"heavy_beta": 11.63, "heavy_poisson": 9.04}
    for i, (scn2, phi, _, _) in enumerate(groups):
        ax.axhline(prod_e2e[scn2], color="tab:red", ls=":", lw=1)
    ax.text(len(groups) - 0.5, prod_e2e["heavy_poisson"] + 1,
            "production GB track e2e gain (r142)", fontsize=7, color="tab:red",
            ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{'B' if 'beta' in g[0] else 'P'} @{g[1]}" for g in groups])
    ax.set_ylabel("GB increment over production agent (%)")
    ax.set_title("(b) E2E increment retention at the four working points")
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("E2E gate: structure-aware mainline keeps its edge through the "
                 "TSN funnel (R168)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig11_e2e_dual_track.png", dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--figs",
                    default="1,2a,2b,3,4,5,6,7,8,9,11")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figs = {f.strip() for f in args.figs.split(",")}
    r142_scales = [
        LOGS / "r142_poisson_heavy_scale100.json",
        LOGS / "r142_poisson_heavy_scale085.json",
        LOGS / "r142_poisson_heavy_scale070.json",
        LOGS / "r142_poisson_heavy_scale050.json",
        LOGS / "r142_poisson_heavy_scale030.json",
    ]
    if figs & {"1"}:
        fig1_disturbance_map(_load("perturb_B_blockage.json"),
                             _load("perturb_C_mixed.json"),
                             [p for p in r142_scales if p.exists()], out)
        print("fig1 ok")
    if figs & {"2a"}:
        fig2a_occlusion(_load("perturb_B_blockage.json"), out)
        print("fig2a ok")
    if figs & {"2b"}:
        fig2b_gb_gf_rate(_load("perturb_B_blockage.json"), out)
        print("fig2b ok")
    if figs & {"3"}:
        fig3_phi_mismatch(_load("perturb_C_mixed.json"),
                          _load("perturb_C_agent_mixed.json"), out)
        print("fig3 ok")
    if figs & {"4"}:
        fig4_mechanism_matrix(_load("perturb_D5_period_reservation.json"), out)
        print("fig4 ok")
    if figs & {"5"}:
        fig5_d6_recovery(_load("perturb_D6_mixed_retrain.json"), out)
        print("fig5 ok")
    if figs & {"6"}:
        fig6_d7b_combo(_load("perturb_E4_phi_matrix.json"), out)
        print("fig6 ok")
    if figs & {"7"}:
        fig7_phi_regime(_load("perturb_E4_phi_matrix.json"), out)
        print("fig7 ok")
    if figs & {"8"}:
        fig8_verify_anchors(_load("perturb_E6_verify_anchors.json"), out)
        print("fig8 ok")
    if figs & {"9"}:
        fig9_neg_results(_load("perturb_E5_chase_alpha_sweep.json"),
                         _load("perturb_E5_qual_gating.json"), out)
        print("fig9 ok")
    if figs & {"11"}:
        fig11_e2e_dual_track(_load("d13_e2e_agent_gate.json"), out)
        print("fig11 ok")
    print(f"outputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
