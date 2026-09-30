"""R68d 辅助 (2026-08-15): 打印 fidelity 轨 pkl 的 Fig.6/7 peak improvement 对照.

用法: python archive/legacy_5g/tools/r68d_fidelity_summary.py [artifacts/legacy_5g/results/paper_figures_results_fidelity.pkl]
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction import scoring

PAPER = {
    "beta_light": 13.71,
    "poisson_light": 8.68,
    "poisson_heavy": 40.13,
    "beta_heavy": 100.0,  # 粗略读图值, 不计入 NormL1(3q)
}

# P5.4 (2026-08-17): 论文口径映射 — Fig.6 (Beta) 引 "at the flow peak"
# (L2084-2087), Fig.7 (Poisson) 引 "for all the subframes" = overall
# (L2110-2122). 之前对 Poisson 也用 peak 窗口属口径误读.
PAPER_METRIC = {
    "beta_light": "peak",
    "beta_heavy": "peak",
    "poisson_light": "overall",
    "poisson_heavy": "overall",
}

# 论文 vs-SCG 目标 (同一段落): BeL 18.29 (peak), PoL 12.97 (overall),
# PoH 88.06 (overall), BeH "six times" ~= 500 (peak, 定性).
PAPER_SCG = {
    "beta_light": 18.29,
    "poisson_light": 12.97,
    "poisson_heavy": 88.06,
    "beta_heavy": 500.0,
}


def main() -> int:
    pkl = sys.argv[1] if len(sys.argv) > 1 else (
        ROOT / "artifacts/legacy_5g/results" / "paper_figures_results_fidelity.pkl")
    d = pickle.load(open(pkl, "rb"))
    fg = d["fig6_7"]
    print(f"generated_at: {d.get('generated_at')}")

    # Fig.8 (R68d 2026-08-17): proposed vs MCG, paper "up to 24.02%"
    f8 = d.get("fig8")
    if f8:
        print("\nFig.8 (mean over 10 runs, agent track, R68d models):")
        for key in ("light_beta", "light_poisson", "heavy_beta",
                    "heavy_poisson"):
            data = f8[key]
            m = {s: float(np.mean(data[s])) for s in (
                "scg_cqf", "mcg_aos_cqf", "proposed_aos_cqf")}
            imp = ((m["proposed_aos_cqf"] - m["mcg_aos_cqf"])
                   / m["mcg_aos_cqf"] * 100)
            scg_low = (m["proposed_aos_cqf"] > m["scg_cqf"])
            print("  %-13s proposed vs MCG (AoS): %+0.2f%%  "
                  "SCG lowest: %s" % (key, imp, scg_low))
        print("  paper: 'up to 24.02%, especially Poisson'")
    print("\nFig.6/7 (paper metric mapping: beta=peak, poisson=overall):")
    for dist in ("beta", "poisson"):
        for scen in ("light", "heavy"):
            key = f"{dist}_{scen}"
            node = fg[dist][scen]
            res = {
                "gb_enhanced_avg": node["gb_enhanced"],
                "mcg_no_gb_avg": node["mcg_no_gb"],
                "flow_counts_avg": node["flow_counts"],
            }
            if "scg" in node:
                res["scg_avg"] = node["scg"]
            m = scoring.improvement_metrics(res, peak_window_mode="paper_peak")
            metric = PAPER_METRIC[key]
            val = m[metric]
            tgt = PAPER[key]
            err = abs(val - tgt) / tgt * 100
            verdict = "PASS" if err <= 15 else "FAIL"
            scg_val = m.get(f"{metric}_scg")
            scg_txt = ""
            if scg_val is not None:
                scg_txt = (" | vs SCG %s %+0.2f%% (paper %0.2f)"
                           % (metric, scg_val, PAPER_SCG[key]))
            print("%-13s %s %+0.2f%% vs paper %0.2f (err %0.1f%%) %s%s"
                  % (key, metric, val, tgt, err, verdict, scg_txt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
