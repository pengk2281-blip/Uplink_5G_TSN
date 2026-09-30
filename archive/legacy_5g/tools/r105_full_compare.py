"""R105: Can we adopt the fidelity recipe as production? A full comparison.

The user's question follows naturally from R104 Fig.8 absolute visual
observation: fidelity looks closer to paper on the 14k ceiling bar.
Does that hold across the full production pipeline? And crucially,
does the fair-compare protocol (R102 same RNG streams per section)
still show fidelity as closer — or was the old pkl proximity a
STREAM-POSITION artifact (fidelity pkl written 08-25 22:23, pre-R102)?

Output: artifacts/legacy_5g/logs/r105_fidelity_vs_cal_full_compare.json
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
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

P99_FIG8 = ROOT / "artifacts/legacy_5g/logs" / "p99_fig8_paper_vs_repro.json"
P99_FIG8_DIG = ROOT / "artifacts/legacy_5g/logs" / "p99_fig8_digitize.json"
CAL_PKL = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
FID_PKL = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results_fidelity.pkl"
FAIR_PKL = ROOT / "artifacts/legacy_5g/results" / "r102_fair_compare.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "r105_full_compare.json"

PAPER_REF = {
    # fig6/7 G1/G4a bands + registered point values (Table digitized)
    # R111 (2026-08-27) 溯源注: BeH 111.65 / PoH 57.06 为本脚本作者
    # R105 期间的一次性手工读图值, 无数字化管线产出; 其中 57.06 与
    # 论文正文自述 "up to 40.13%" (docs/literature/original_paper.md L2120) 矛盾. 两者均已降级
    # 为无溯源次级参考 (assumptions.py PAPER_TARGETS digitized_reference),
    # 不作为判分锚. 判分锚 = 论文正文: BeH 定性 >100%, PoH 40.13.
    "BeL_peak": 13.71, "PoL_overall": 8.68,
    "BeH_peak": 111.65, "PoH_overall": 57.06,
}

SCEN4 = ("light_beta", "light_poisson", "heavy_beta", "heavy_poisson")
SCH3 = ("scg", "mcg", "prop")
LONG = {"scg": "scg_aos_cqf", "mcg": "mcg_aos_cqf", "prop": "proposed_aos_cqf"}


def loadp(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def fig6_7_metrics(pkg_fig6_7):
    """Standard caliber. pkg_fig6_7 = {dist: {light|heavy: {gb_enhanced,...}}}."""
    out = {}
    for dist in ("beta", "poisson"):
        out[dist] = {}
        for scen in ("light", "heavy"):
            d = pkg_fig6_7[dist][scen]
            gb = np.asarray(d["gb_enhanced"], dtype=float)
            mcg = np.asarray(d["mcg_no_gb"], dtype=float)
            fc = np.asarray(d["flow_counts"], dtype=float)
            pk = int(0.4 * len(fc)) if dist == "beta" else int(np.argmax(fc))
            w = slice(max(pk - 5, 0), min(pk + 6, len(fc)))
            peak = 100.0 * (gb[w].mean() - mcg[w].mean()) / mcg[w].mean()
            ov = 100.0 * (gb.mean() - mcg.mean()) / mcg.mean()
            out[dist][scen] = {"peak": round(float(peak), 2),
                               "overall": round(float(ov), 2)}
    return out


def fig8_abs(pkg_fig8):
    """{scen_key: {scg, mcg, prop: mean_abs}}."""
    out = {}
    for key in SCEN4:
        d = pkg_fig8.get(key, {})
        per = {}
        for s in SCH3:
            if s in d and hasattr(d[s], "__len__"):
                arr = np.asarray(d[s], dtype=float)
                per[s] = round(float(arr.mean()), 1)
            elif LONG[s] in d:
                arr = np.asarray(d[LONG[s]], dtype=float)
                per[s] = round(float(arr.mean()), 1)
        if per:
            out[key] = per
    return out


def fig8_abs_from_fair(pkg):
    """Fair pkg.fig8_agent has {ct: {scen_key: {long_scheme: mean}}}."""
    out = {"calibration": {}, "fidelity": {}}
    for ct in ("calibration", "fidelity"):
        for key in SCEN4:
            d = pkg["fig8_agent"][ct].get(key, {})
            row = {}
            for s in SCH3:
                v = d.get(LONG[s])
                if v is not None:
                    row[s] = round(float(v), 1)
            if row:
                out[ct][key] = row
    return out


def fig8_gb_eff_rel(abs_row):
    """Per scen_key: relative gb_eff%."""
    out = {}
    for key, row in abs_row.items():
        if "mcg" in row and "prop" in row and row["mcg"]:
            out[key] = round(100.0 * (row["prop"] - row["mcg"]) / row["mcg"], 2)
    return out


def fig11_12_plateau(pkg_fig11_12):
    """Returns {light|heavy: {beta|poisson: {cmappo_ep300_last10, ddqn_ep300_last10}}}."""
    out = {}
    for scen in ("light", "heavy"):
        out[scen] = {}
        for dist in ("beta", "poisson"):
            d = pkg_fig11_12[scen][dist]
            r = np.asarray(d["cmappo_rewards"], dtype=float)
            dd = np.asarray(d["ddqn_rewards"], dtype=float)
            row = {}
            if len(r) >= 300:
                row["cmappo_ep300"] = round(float(r[-10:].mean()), 1)
                row["cmappo_max"] = round(float(r.max()), 1)
            if len(dd) >= 300:
                row["ddqn_ep300"] = round(float(dd[-10:].mean()), 1)
            out[scen][dist] = row
    return out


def main() -> int:
    cal = loadp(CAL_PKL)
    fid = loadp(FID_PKL)
    fair = loadp(FAIR_PKL)
    with open(P99_FIG8) as f:
        p99 = json.load(f)

    # --- fig6_7 ---
    cal67 = fig6_7_metrics(cal["fig6_7"])
    fid67 = fig6_7_metrics(fid["fig6_7"])
    # Standard reference points (R101 G1/G4a): BeL = beta.peak.light,
    # PoL = poisson.overall.light, BeH = beta.peak.heavy, PoH = poisson.overall.heavy
    BeL_paper = PAPER_REF["BeL_peak"]
    PoL_paper = PAPER_REF["PoL_overall"]
    BeH_paper = PAPER_REF["BeH_peak"]
    PoH_paper = PAPER_REF["PoH_overall"]
    fig67_res = {}
    for name, d in (("calibration", cal67), ("fidelity", fid67)):
        Bel = d["beta"]["light"]["peak"]
        Pol = d["poisson"]["light"]["overall"]
        BeH = d["beta"]["heavy"]["peak"]
        PoH = d["poisson"]["heavy"]["overall"]
        fig67_res[name] = {
            "BeL_peak_vs_paper": Bel, "BeL_delta": round(Bel - BeL_paper, 2),
            "PoL_overall_vs_paper": Pol, "PoL_delta": round(Pol - PoL_paper, 2),
            "BeH_peak_vs_paper": BeH, "BeH_delta": round(BeH - BeH_paper, 2),
            "PoH_overall_vs_paper": PoH, "PoH_delta": round(PoH - PoH_paper, 2),
            "L1_sum_abs_delta_4q": round(
                abs(Bel - BeL_paper) + abs(Pol - PoL_paper)
                + abs(BeH - BeH_paper) + abs(PoH - PoH_paper), 2),
        }

    # --- fig8 absolute ---
    cal8_abs = fig8_abs(cal["fig8"])
    fid8_abs = fig8_abs(fid["fig8"])
    paper8_abs = {key: {s: p99["paper"][key][s] for s in SCH3} for key in SCEN4}

    # fig8 under FAIR (stream-matched) protocol
    fair8 = fig8_abs_from_fair(fair)

    # fig8 relative gb_eff for all 3 data sources
    rel_cal8 = fig8_gb_eff_rel(cal8_abs)
    rel_fid8 = fig8_gb_eff_rel(fid8_abs)
    rel_paper8 = fig8_gb_eff_rel(paper8_abs)
    rel_fair_cal8 = fig8_gb_eff_rel(fair8["calibration"])
    rel_fair_fid8 = fig8_gb_eff_rel(fair8["fidelity"])

    # Distance metrics: per 4-scenarios L1 delta_abs against paper on absolute
    def l1_abs(abs_map):
        total = 0.0
        cells = 0
        for key in SCEN4:
            if key not in abs_map:
                continue
            for s in SCH3:
                if s in abs_map[key] and s in paper8_abs.get(key, {}):
                    total += abs(abs_map[key][s] - paper8_abs[key][s])
                    cells += 1
        return round(total, 1), cells

    cal8_abs_l1, n_cells8 = l1_abs(cal8_abs)
    fid8_abs_l1, _ = l1_abs(fid8_abs)
    fair_cal8_abs_l1, _ = l1_abs(fair8["calibration"])
    fair_fid8_abs_l1, _ = l1_abs(fair8["fidelity"])

    # 4scen L1 on relative gb_eff vs paper
    def l1_rel(rel_map):
        total = 0.0
        n = 0
        for key in SCEN4:
            if key in rel_map and key in rel_paper8:
                total += abs(rel_map[key] - rel_paper8[key])
                n += 1
        return round(total, 2), n
    rel_cal_l1, n_rel = l1_rel(rel_cal8)
    rel_fid_l1, _ = l1_rel(rel_fid8)
    rel_fair_cal_l1, _ = l1_rel(rel_fair_cal8)
    rel_fair_fid_l1, _ = l1_rel(rel_fair_fid8)

    # --- fig11/12 plateau (no paper digitization for plateaus; we compare
    # against DDQN since paper's PPO >= DDQN is the standard claim)
    cal_1112 = fig11_12_plateau(cal["fig11_12"])
    fid_1112 = fig11_12_plateau(fid["fig11_12"])
    for obj in (cal_1112, fid_1112):
        for scen, d in obj.items():
            for dist, v in d.items():
                cppo = v.get("cmappo_ep300")
                ddqn = v.get("ddqn_ep300")
                if cppo and ddqn:
                    v["cppo_over_ddqn_ratio"] = round(cppo / ddqn, 3)
                else:
                    v["cppo_over_ddqn_ratio"] = None

    # ====== central verdicts ======
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"),
           "fig6_7_4q_static": fig67_res,
           "fig8_absolute": {
               "paper": paper8_abs,
               "calibration_pkl": cal8_abs, "fidelity_pkl": fid8_abs,
               "fair_calibration_stream_matched": fair8["calibration"],
               "fair_fidelity_stream_matched": fair8["fidelity"],
               "L1_abs_vs_paper": {
                   "calibration_pkl": cal8_abs_l1, "fidelity_pkl": fid8_abs_l1,
                   "fair_calibration": fair_cal8_abs_l1,
                   "fair_fidelity": fair_fid8_abs_l1,
                   "n_cells": n_cells8,
               }
           },
           "fig8_relative_gb_eff": {
               "paper": rel_paper8,
               "calibration_pkl": rel_cal8, "fidelity_pkl": rel_fid8,
               "fair_calibration": rel_fair_cal8,
               "fair_fidelity": rel_fair_fid8,
               "L1_rel_vs_paper": {
                   "calibration_pkl": rel_cal_l1, "fidelity_pkl": rel_fid_l1,
                   "fair_calibration": rel_fair_cal_l1,
                   "fair_fidelity": rel_fair_fid_l1,
                   "n_cells": n_rel,
               }
           },
           "fig11_12_plateau": {
               "calibration": cal_1112, "fidelity": fid_1112,
           },
           "verdict": {},
           }
    # --- verdict synthesis ---
    # Question 1: is fidelity Fig.8 abs proximity genuine or RNG artifact?
    # Compare pkl-fidelity proximity vs fair-fidelity proximity. If fair
    # proximity collapses, then the proximity was coincidence (different
    # stream layout).
    hp_prop_fair_cal = fair8["calibration"]["heavy_poisson"].get("prop")
    hp_prop_fair_fid = fair8["fidelity"]["heavy_poisson"].get("prop")
    hp_prop_paper = paper8_abs["heavy_poisson"]["prop"]
    out["verdict"]["fig8_hp_prop_distance_paper"] = {
        "paper": hp_prop_paper,
        "calibration_pkl_delta": round(cal8_abs["heavy_poisson"]["prop"] - hp_prop_paper, 1),
        "fidelity_pkl_delta": round(fid8_abs["heavy_poisson"]["prop"] - hp_prop_paper, 1),
        "fair_calibration_delta": round(hp_prop_fair_cal - hp_prop_paper, 1) if hp_prop_fair_cal else None,
        "fair_fidelity_delta": round(hp_prop_fair_fid - hp_prop_paper, 1) if hp_prop_fair_fid else None,
        "note": "If fair_calibration and fair_fidelity are close on this metric, the old pkl gap was a stream-layout artifact, not a recipe effect.",
    }
    # Question 2: overall fig6/7+8 combined L1 sum: which recipe wins?
    out["verdict"]["combined_fig67_fig8L1"] = {
        "calibration_pkl_L1_sum": round(
            fig67_res["calibration"]["L1_sum_abs_delta_4q"] + cal8_abs_l1, 2),
        "fidelity_pkl_L1_sum": round(
            fig67_res["fidelity"]["L1_sum_abs_delta_4q"] + fid8_abs_l1, 2),
    }

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:5000])
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
