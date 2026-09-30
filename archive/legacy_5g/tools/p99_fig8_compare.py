"""P99: 论文 Fig.8 数字化值 vs 复现双轨全量对照.

论文值 (archive/legacy_5g/tools/p99_fig8_digitize_main.py 从 PDF 矢量提取, 标定验证:
heavy_poisson Prop_AoS/MCG_AoS = +24.01% ≈ 论文宣称 24.02%).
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
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# 论文 Fig.8 数字化值 (bar 顺序: SCG+CQF, SCG+AoS, MCG+CQF, MCG+AoS, Prop+CQF, Prop+AoS)
PAPER = {
    "light_beta":     [3211.5, 3239.0, 5734.2, 5800.4, 6325.5, 6399.5],
    "light_poisson":  [3529.5, 3555.0, 6423.0, 6472.9, 6834.3, 6883.6],
    "heavy_beta":     [2780.9, 2810.4, 7375.9, 7514.0, 9085.2, 9157.7],
    "heavy_poisson":  [4426.1, 4482.6, 10949.8, 11193.1, 13727.3, 13880.9],
}
SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
           "proposed_cqf", "proposed_aos_cqf"]


def load(name):
    with open(ROOT / "artifacts/legacy_5g/results" / name, "rb") as f:
        return pickle.load(f)["fig8"]


def means(fig8, scen):
    s = fig8[scen]
    return [float(np.mean(s[k])) for k in SCHEMES]


def report(tag, fig8):
    print(f"===== {tag} =====")
    print(f"{'scenario':<14} {'SCG':>8} {'MCG':>8} {'Prop':>8} "
          f"{'GB_eff':>8} {'SCG_ratio':>9} {'AoS_eff':>8}")
    rows = {}
    for scen in ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]:
        m = means(fig8, scen)
        scg = m[1]   # SCG+AoS
        mcg = m[3]   # MCG+AoS
        prop = m[5]  # Prop+AoS
        gb = 100 * (prop - mcg) / mcg
        scg_ratio = 100 * (prop - scg) / scg
        aos = 100 * (m[5] - m[4]) / m[4]  # AoS vs CQF on proposed
        rows[scen] = {"scg": scg, "mcg": mcg, "prop": prop,
                      "gb_eff": gb, "scg_ratio": scg_ratio, "aos_eff": aos}
        print(f"{scen:<14} {scg:8.0f} {mcg:8.0f} {prop:8.0f} "
              f"{gb:+7.2f}% {scg_ratio:+8.2f}% {aos:+7.2f}%")
    return rows


def paper_report():
    print("===== PAPER (digitized) =====")
    print(f"{'scenario':<14} {'SCG':>8} {'MCG':>8} {'Prop':>8} "
          f"{'GB_eff':>8} {'SCG_ratio':>9} {'AoS_eff':>8}")
    rows = {}
    for scen, v in PAPER.items():
        scg, mcg, prop = v[1], v[3], v[5]
        gb = 100 * (prop - mcg) / mcg
        scg_ratio = 100 * (prop - scg) / scg
        aos = 100 * (v[5] - v[4]) / v[4]
        rows[scen] = {"scg": scg, "mcg": mcg, "prop": prop,
                      "gb_eff": gb, "scg_ratio": scg_ratio, "aos_eff": aos}
        print(f"{scen:<14} {scg:8.0f} {mcg:8.0f} {prop:8.0f} "
              f"{gb:+7.2f}% {scg_ratio:+8.2f}% {aos:+7.2f}%")
    return rows


def main() -> int:
    paper = paper_report()
    cal = report("REPRO CALIBRATION", load("paper_figures_results.pkl"))
    fid = report("REPRO FIDELITY", load("paper_figures_results_fidelity.pkl"))

    print("\n===== DELTA (repro - paper), pp =====")
    print(f"{'scenario':<14} {'dSCG':>8} {'dMCG':>8} {'dProp':>8} "
          f"{'dGB_cal':>8} {'dGB_fid':>8}")
    out = {"paper": paper, "cal": cal, "fid": fid}
    for scen in PAPER:
        p = paper[scen]
        dc, df = cal[scen], fid[scen]
        print(f"{scen:<14} {dc['scg'] - p['scg']:+8.0f} "
              f"{dc['mcg'] - p['mcg']:+8.0f} {dc['prop'] - p['prop']:+8.0f} "
              f"{dc['gb_eff'] - p['gb_eff']:+7.2f} {df['gb_eff'] - p['gb_eff']:+7.2f}")
    with open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig8_paper_vs_repro.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved artifacts/legacy_5g/logs/p99_fig8_paper_vs_repro.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
