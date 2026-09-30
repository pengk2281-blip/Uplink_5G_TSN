"""P93 (2026-08-22): R71 RL-hyperparameter adoption verification.

Compares the post-adoption production pkl (retrained agents, Table III
lr=1e-3 / xi=0.9 / clip=0.1) against the pre-adoption backup
(artifacts/legacy_5g/results/backup_pre_r71_rl_hyperparams/):

1. fig8: six-scheme means per case; proposed-vs-MCG improvement new vs
   old (paper claim "up to 24.02%"); AoS+CQF == CQF elementwise; SCG
   lowest of the 6 schemes.
2. fig11_12: PPO reward curve rises in all 4 cases (last10 - first10 > 0)
   and final PPO > final DDQN in all 4 (paper Fig.11/12 qualitative
   claim); new vs old summary side by side.
3. carry-forward: fig5 / fig6_7 / fig9_10 value-identical (R71 changes
   only the RL layer; static/TSN paths untouched).

Pre-registered acceptance:
  A1 fig8: SCG lowest in 4/4, AoS==CQF in 4/4; proposed-vs-MCG within
     the paper band (<=24.02%) or, if exceeded, not by more than the
     pre-adoption excess (retrain-noise tolerance).
  A2 fig11_12: PPO rises 4/4 AND final PPO>DDQN 4/4.
  A3 carry-forward diff == 0 for fig5/fig6_7/fig9_10.

Run:    python archive/legacy_5g/tools/p93_r71_adoption_verify.py
Output: artifacts/legacy_5g/logs/p93_r71_adoption_verify.json (+ stdout report)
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

NEW = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
OLD = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r71_rl_hyperparams" / "paper_figures_results.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "p93_r71_adoption_verify.json"

SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
           "proposed_cqf", "proposed_aos_cqf"]
CASES8 = ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]
CASES11 = [("light", "beta"), ("light", "poisson"), ("heavy", "beta"), ("heavy", "poisson")]


def deep_diff(a, b):
    diffs, ref_diffs = 0, 0
    if type(a) != type(b):
        try:
            if float(a) == float(b):
                return 0, 0
        except Exception:
            pass
        return 1, 0
    if isinstance(a, dict):
        for k in set(a.keys()) | set(b.keys()):
            if k not in a or k not in b:
                diffs += 1
                continue
            d, r = deep_diff(a[k], b[k])
            diffs += d
            ref_diffs += r
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            diffs += 1
        else:
            for x, y in zip(a, b):
                d, r = deep_diff(x, y)
                diffs += d
                ref_diffs += r
    else:
        try:
            aa, bb = np.asarray(a), np.asarray(b)
            if aa.shape == bb.shape and np.issubdtype(aa.dtype, np.number):
                if not np.array_equal(aa, bb):
                    diffs += 1
            elif a != b:
                ref_diffs += 1
        except Exception:
            if a != b:
                ref_diffs += 1
    return diffs, ref_diffs


def main() -> int:
    new = pickle.load(open(NEW, "rb"))
    old = pickle.load(open(OLD, "rb"))
    report = {"fig8": {}, "fig11_12": {}, "carry_forward": {}, "verdict": {}}

    # ------------------------------------------------------------ fig8
    print("=" * 78)
    print("1) fig8 (calibration, retrained agents, Table III hyperparams)")
    print("=" * 78)
    a1_band, a1_scg, a1_aos = True, True, True
    for case in CASES8:
        nd, od = new["fig8"][case], old["fig8"][case]
        nm = {s: float(np.mean(nd[s])) for s in SCHEMES}
        om = {s: float(np.mean(od[s])) for s in SCHEMES}
        imp_new = (nm["proposed_cqf"] - nm["mcg_cqf"]) / nm["mcg_cqf"] * 100
        imp_old = (om["proposed_cqf"] - om["mcg_cqf"]) / om["mcg_cqf"] * 100
        aos_eq = all(
            np.array_equal(np.asarray(nd[f"{p}_aos_cqf"]), np.asarray(nd[f"{p}_cqf"]))
            for p in ("scg", "mcg", "proposed"))
        scg_lowest = max(nm["scg_cqf"], nm["scg_aos_cqf"]) <= min(
            nm["mcg_cqf"], nm["mcg_aos_cqf"], nm["proposed_cqf"], nm["proposed_aos_cqf"])
        excess_new = max(0.0, imp_new - 24.02)
        excess_old = max(0.0, imp_old - 24.02)
        a1_band &= excess_new <= max(excess_old, 1e-9)
        a1_scg &= scg_lowest
        a1_aos &= aos_eq
        report["fig8"][case] = {
            "proposed_vs_mcg_new": round(imp_new, 2),
            "proposed_vs_mcg_old": round(imp_old, 2),
            "aos_eq_cqf": bool(aos_eq),
            "scg_lowest": bool(scg_lowest),
            "scheme_means_new": {k: round(v, 1) for k, v in nm.items()},
        }
        print(f"[{case}] vs-MCG new={imp_new:+.2f}% (old {imp_old:+.2f}%, "
              f"paper<=24.02%)  AoS==CQF={aos_eq}  SCG lowest={scg_lowest}")

    # --------------------------------------------------------- fig11_12
    print("\n" + "=" * 78)
    print("2) fig11_12 (in-run training curves, Table III hyperparams)")
    print("=" * 78)
    a2_rise, a2_beat = True, True
    for scen, dist in CASES11:
        nd = new["fig11_12"][scen][dist]
        od = old["fig11_12"][scen][dist]
        nr, nrd = nd["cmappo_rewards"], nd["ddqn_rewards"]
        orr, ordd = od["cmappo_rewards"], od["ddqn_rewards"]

        def curve_stats(r, rd):
            first10 = float(np.mean(r[:10]))
            final10 = float(np.mean(r[-10:]))
            dfirst10 = float(np.mean(rd[:10])) if rd else float("nan")
            dfinal10 = float(np.mean(rd[-10:])) if rd else float("nan")
            return {
                "ppo_first10": round(first10, 1),
                "ppo_final10": round(final10, 1),
                "ppo_rise": round(final10 - first10, 1),
                "ddqn_final10": round(dfinal10, 1),
                "ppo_gt_ddqn": bool(final10 > dfinal10) if rd else None,
            }

        ns = curve_stats(nr, nrd)
        os_ = curve_stats(orr, ordd)
        rises = ns["ppo_rise"] > 0
        a2_rise &= rises
        a2_beat &= bool(ns["ppo_gt_ddqn"])
        report["fig11_12"][f"{scen}_{dist}"] = {"new": ns, "old": os_}
        print(f"[{scen}_{dist}] new rise={ns['ppo_rise']:+.1f} final10="
              f"{ns['ppo_final10']:.0f} vs DDQN {ns['ddqn_final10']:.0f} "
              f"(old rise={os_['ppo_rise']:+.1f}, final {os_['ppo_final10']:.0f})")

    # ----------------------------------------------------- carry-forward
    print("\n" + "=" * 78)
    print("3) carry-forward: fig5 / fig6_7 / fig9_10 (must be untouched)")
    print("=" * 78)
    a3 = True
    for key in ("fig5", "fig6_7", "fig9_10"):
        d, r = deep_diff(new[key], old[key], )
        report["carry_forward"][key] = {"value_diffs": d, "object_ref_diffs": r}
        print(f"  {key:<10} value_diffs={d}  object_ref_diffs={r}")
        a3 &= (d == 0)

    verdict = {
        "A1_fig8_band_scg_aos": bool(a1_band and a1_scg and a1_aos),
        "A2_fig11_12_rise_and_beat": bool(a2_rise and a2_beat),
        "A3_carry_forward_untouched": bool(a3),
    }
    verdict["OVERALL"] = all(verdict.values())
    report["verdict"] = verdict
    report["generated_at"] = datetime.now().isoformat(timespec="seconds")

    print("\n" + "=" * 78)
    print(json.dumps(verdict, indent=1))
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"saved {OUT}")
    return 0 if verdict["OVERALL"] else 1


if __name__ == "__main__":
    sys.exit(main())
