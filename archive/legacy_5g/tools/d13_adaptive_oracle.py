"""P0-1 (reviewer audit): phi-aware adaptive scheme upper bound on E4 data.

The D7-B mainline agent degrades at phi=0 vs the production agent (beta -15.8%,
poisson -27%); the feature-agent increment over 'mechanism + production agent'
(ctrl_stg) is only significant at phi>=0.5-0.75. This script quantifies, with
NO new training (closed-form on artifacts/legacy_5g/logs/perturb_E4_phi_matrix.json):

  1. always-d7b vs always-ctrl (current mainline vs production) per phi;
  2. per-phi oracle  = max{ctrl, ctrl_stg, d7b}  (adaptive upper bound);
  3. deployable threshold rule: phi < tau -> ctrl_stg (mechanism + prod agent),
     phi >= tau -> d7b; tau scanned over {0.25, 0.5, 0.75}; phi=0 automatically
     falls back to the production agent because ctrl_stg(0) == ctrl(0);
  4. gap(rule, oracle) = remaining headroom for a learned/estimator-based switch.

Outputs: artifacts/legacy_5g/logs/d13_adaptive_oracle.json + artifacts/legacy_5g/figures/paper_d13/fig_adaptive_gate.png
Read-only probe: production files untouched.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
E4 = ROOT / "artifacts/legacy_5g/logs" / "perturb_E4_phi_matrix.json"
OUT_JSON = ROOT / "artifacts/legacy_5g/logs" / "d13_adaptive_oracle.json"
OUT_PNG = ROOT / "artifacts/legacy_5g/figures" / "paper_d13" / "fig_adaptive_gate.png"

SCNS = ["heavy_beta", "heavy_poisson"]
AGENT_COLS = ["d6_agent", "d7b_agent", "ctrl_agent", "ctrl_stg_agent"]


def gb_of(row, col):
    v = row[col]
    return v if isinstance(v, (int, float)) else v["gb_mean"]


def _runs_of(rows, col):
    return [r[col]["gb_runs"] for r in rows]


def main() -> int:
    e4 = json.loads(E4.read_text(encoding="utf-8"))
    tau_candidates = (0.25, 0.5, 0.75)
    out = {}
    for scn in SCNS:
        rows = sorted(e4["rows"][scn], key=lambda r: r["phi"])
        phis = [r["phi"] for r in rows]
        cols = {c: [gb_of(r, c) for r in rows] for c in
                ["static_base", "static_srp", "d6_agent", "d7b_agent",
                 "ctrl_agent", "ctrl_stg_agent"]}
        n = len(phis)
        oracle = [max(cols["ctrl_agent"][i], cols["ctrl_stg_agent"][i],
                      cols["d7b_agent"][i]) for i in range(n)]
        always_d7b = sum(cols["d7b_agent"])
        always_ctrl = sum(cols["ctrl_agent"])
        oracle_sum = sum(oracle)
        rules = {}
        for tau in tau_candidates:
            rule = [cols["ctrl_stg_agent"][i] if phis[i] < tau
                    else cols["d7b_agent"][i] for i in range(n)]
            rules[str(tau)] = {"values": rule, "sum": sum(rule)}
        out[scn] = {
            "phis": phis,
            "gb_by_col": cols,
            "oracle_per_phi": oracle,
            "sums": {
                "always_d7b": always_d7b,
                "always_ctrl": always_ctrl,
                "oracle": oracle_sum,
                "rule_tau0p5": rules["0.5"]["sum"],
            },
            "rules": rules,
            "phi0_gb": {c: cols[c][0] for c in
                        ["d7b_agent", "ctrl_agent", "ctrl_stg_agent"]},
        }
        print(f"== {scn} (sum over phi 0..1, 5 points)")
        print(f"  always-d7b   = {always_d7b:.0f}")
        print(f"  always-ctrl  = {always_ctrl:.0f}")
        print(f"  oracle       = {oracle_sum:.0f} "
              f"(+{(oracle_sum / always_d7b - 1) * 100:.1f}% vs d7b)")
        for tau in tau_candidates:
            s = rules[str(tau)]["sum"]
            print(f"  rule tau={tau}: {s:.0f} "
                  f"(+{(s / always_d7b - 1) * 100:.1f}% vs d7b, "
                  f"{(oracle_sum - s) / oracle_sum * 100:.1f}% of oracle headroom left)")
        print(f"  phi=0 gb: d7b={cols['d7b_agent'][0]:.0f} "
              f"ctrl={cols['ctrl_agent'][0]:.0f} ctrl_stg={cols['ctrl_stg_agent'][0]:.0f}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, scn in zip(axes, SCNS):
        o = out[scn]
        phis = o["phis"]
        style = {"ctrl_agent": ("tab:green", "^:", "Production agent"),
                 "ctrl_stg_agent": ("tab:orange", "v--", "Mechanism + prod agent"),
                 "d7b_agent": ("tab:red", "o-", "D7-B feature agent (mainline)")}
        # per-phi mean + 3-run std for the two deployable agent columns
        runs_map = {c: [gb_of(r, c) for r in rows] for c in ["ctrl_agent", "ctrl_stg_agent", "d7b_agent"]}
        import statistics as _st
        for c, (color, mk, lab) in style.items():
            mean = o["gb_by_col"][c]
            err = [_st.stdev(r) if len(r) > 1 else 0.0 for r in
                   (_runs_of(rows, c))]
            ax.errorbar(phis, mean, yerr=err, fmt=mk, color=color, label=lab,
                        markersize=5, capsize=2.5, linewidth=1.4)
        ax.plot(phis, o["oracle_per_phi"], "k--", label="Oracle (per-phi max)",
                linewidth=1.6)
        ax.plot(phis, o["rules"]["0.5"]["values"], "b:",
                label="Rule phi<0.5->ctrl_stg, >=0.5->d7b", linewidth=1.6)
        ax.set_title("Heavy Beta" if scn == "heavy_beta" else "Heavy Poisson")
        ax.set_xlabel("Periodic-traffic ratio phi")
        ax.set_ylabel("successful flows (GB-enhanced)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper center")
    fig.suptitle("P0-1: phi-aware adaptive scheme closes the phi=0 regression "
                 "(E4 closed form, no retraining)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    OUT_JSON.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"evidence -> {OUT_JSON}\nfigure   -> {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
