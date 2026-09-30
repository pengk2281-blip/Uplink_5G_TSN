# -*- coding: utf-8 -*-
"""R124 probe: compare post-retrain Fig.8 (calibration) vs pre-retrain backup."""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

OLD = ROOT / "artifacts/legacy_5g/results" / "backup_pre_retrain_r114fix" / "paper_figures_results.pkl"
NEW = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results_retrain_cal.pkl"
SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf", "proposed_cqf", "proposed_aos_cqf"]
CASES = ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]

def means(fig8, scen):
    return [st.mean(fig8[scen][k]) for k in SCHEMES]

def row(m):
    scg, mcg, prop = m[1], m[3], m[5]
    return {
        "scg": scg, "mcg": mcg, "prop": prop,
        "gb_eff": 100 * (prop - mcg) / mcg,
        "vs_scg": 100 * (prop - scg) / scg,
        "scg_mcg_ratio": scg / mcg,
    }

old = pickle.load(open(OLD, "rb"))
new = pickle.load(open(NEW, "rb"))
of8, nf8 = old["fig8"], new["fig8"]

print(f"{'case':<14} {'GB_eff old->new':>18} {'vsSCG old->new':>18} {'SCG/MCG old->new':>20} {'dSCG':>8} {'dMCG':>8} {'dProp':>8}")
worst = 0.0
for c in CASES:
    r_o, r_n = row(means(of8, c)), row(means(nf8, c))
    dgb = r_n["gb_eff"] - r_o["gb_eff"]
    dvs = r_n["vs_scg"] - r_o["vs_scg"]
    dr = r_n["scg_mcg_ratio"] - r_o["scg_mcg_ratio"]
    dscg = r_n["scg"] - r_o["scg"]
    dmcg = r_n["mcg"] - r_o["mcg"]
    dprop = r_n["prop"] - r_o["prop"]
    worst = max(worst, abs(dgb), abs(dvs))
    print(f"{c:<14} {r_o['gb_eff']:+7.2f} -> {r_n['gb_eff']:+7.2f} ({dgb:+6.2f})  "
          f"{r_o['vs_scg']:+7.2f} -> {r_n['vs_scg']:+7.2f} ({dvs:+6.2f})  "
          f"{r_o['scg_mcg_ratio']:.4f} -> {r_n['scg_mcg_ratio']:.4f} ({dr:+.4f})  "
          f"{dscg:+8.1f} {dmcg:+8.1f} {dprop:+8.1f}")
print(f"\nmax |dGB_eff| or |dvsSCG| = {worst:.2f} pp")
