"""Template-B Fig.13: aligned working point at phi=0.75, e2e aos_cqf, 5-seed CI.
Sources: artifacts/legacy_5g/logs/conserved_regime_summary.json (R173 phi0/base/srp/random),
artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json (R174/R175 aligned production ctrl, seed-42 3-run
labelled in prose; 5-seed means for ctrl come from R174 eval rows), and
artifacts/legacy_5g/logs/dedicated_grant_summary.json (R179 det_hi_bal ceiling).
Regenerable: python extensions/legacy_5g/tools/paper_d13_fig_main_result.py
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

def load(rel: str) -> dict:
    return json.load(io.open(ROOT / rel, encoding="utf-8"))

cons = load("artifacts/legacy_5g/logs/conserved_regime_summary.json")["summary"]
g5 = load("artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json")["rows"]
ded = load("artifacts/legacy_5g/logs/dedicated_grant_summary.json")["summary"]

def cell(scn: str, phi: str, col: str):
    return cons[scn][phi][col]["e2e"]

rows = {}
for scn, tag in (("heavy_beta", "Beta"), ("heavy_poisson", "Poisson")):
    rows[tag] = {
        "phi0":     cell(scn, "0.0",  "base_slot0"),
        "ctrl":     g5[scn]["means"]["ctrl"],
        "base":     cell(scn, "0.75", "base_slot0"),
        "srp":      cell(scn, "0.75", "srp"),
        "random":   cell(scn, "0.75", "random_base"),
        "det_bal":  ded[scn]["cells"]["det_hi_bal"]["0.75"]["e2e"],
    }

order = ["phi0", "ctrl", "base", "srp", "random", "det_bal"]
labels = {
    "phi0":    "event-only\nphi=0 anchor",
    "ctrl":    "aligned prod.\nCMA-PPO ctrl",
    "base":    "gb slot-0\n(levers off)",
    "srp":     "gb + SRp\n(mechanism)",
    "random":  "random phase\n(struct-blind)",
    "det_bal": "dedicated grants\n+ offsets (R179)",
}
colors = {
    "phi0": "#bdbdbd", "ctrl": "#f4a582", "base": "#d7191c",
    "srp": "#2c7bb6", "random": "#1a9641", "det_bal": "#7b3294",
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
for ax, tag in zip(axes, ("Beta", "Poisson")):
    r = rows[tag]
    means = [r[k][0] for k in order]
    cis = [r[k][1] for k in order]
    ax.bar(range(len(order)), means, yerr=cis, capsize=4,
           color=[colors[k] for k in order], edgecolor="black", linewidth=0.6,
           error_kw=dict(ecolor="black", lw=1.0))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[k] for k in order], fontsize=7.5)
    ax.set_ylabel("e2e success (flows / 300 sf, aos_cqf)")
    ax.set_title(f"{tag} @ phi=0.75, aligned domain", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for i, (m, c) in enumerate(zip(means, cis)):
        ax.text(i, m + c + 60, f"{m:.0f}", ha="center", fontsize=7.5)
print(json.dumps({t: {k: v for k, v in r.items()} for t, r in rows.items()}, ensure_ascii=False, indent=1))
fig.tight_layout()
out = ROOT / "artifacts/legacy_5g/figures/paper_d13/fig13_main_result.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300)
print("saved", out)
