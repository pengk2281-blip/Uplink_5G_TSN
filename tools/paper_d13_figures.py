"""D13 paper figures (paper_draft_outline_d13.md §4): read logs JSON -> PNG.

Figures (English labels, Agg backend; no production file touched):
  fig2a_e2e_ratio.png    B-blockage (R154): e2e success ratio vs occlusion dB
  fig2b_gb_gf_rate.png   B-blockage: GB tx success rate + GF success rate
  fig3_phi_mismatch.png  mixed traffic (R155/R156): successful flows vs phi
  fig7_phi_regime.png    E4 phi matrix (R162): columns vs phi with regime band

Usage: python tools/paper_d13_figures.py [--out figures/paper_d13] [--figs 2a,2b,3,7]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUT_DIR = ROOT / "figures" / "paper_d13"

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--figs", default="2a,2b,3,7")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figs = {f.strip() for f in args.figs.split(",")}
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
    if figs & {"7"}:
        fig7_phi_regime(_load("perturb_E4_phi_matrix.json"), out)
        print("fig7 ok")
    print(f"outputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
