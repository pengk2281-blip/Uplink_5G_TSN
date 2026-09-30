"""P101 (2026-08-26): PRE-REGISTERED full-knob-removal evaluation.

Hypothesis (from P100 D-tie open observation, assumptions.py
R100_P100_CALIBRATION_KNOB_ABLATION.d_tie_open_observation): at
fc=2.5GHz the three light-side calibration knobs (K1
decode_strongest+9dB / K2 filter=all / K3 polling=1.25) can be
REMOVED entirely (calibration light physics -> paper-literal, same
as fidelity) without regressing any figure family. This realizes the
R68c prescription "unified literal physics + a CMA-PPO that can
actually learn" fully: after removal the two tracks differ ONLY in
RL training method (batch-enhanced vs literal six-key).

Stages (all seed 42, 1000sf):
  A  retrain 2 light calibration agents under literal physics
     (reproduction/entrypoints/train_cmappo_aligned.py --scenarios light) 
     -> artifacts/legacy_5g/logs/p101_light_retrain.log
  B  calibration pipeline rerun fig 6,7,8 (static Fig.6/7 + agent
     Fig.8, 10 runs) -> artifacts/legacy_5g/logs/p101_fig678_rerun.log
  C  calibration in-run fig 11,12 -> artifacts/legacy_5g/logs/p101_fig1112_rerun.log
  D  THIS SCRIPT adjudicates G1-G5 (user gate follows).

PRE-REGISTERED criteria (locked & committed BEFORE stage A ran):
  G1 Fig.6/7 light (official caliber from stage B log; BeL = peak
     window, PoL = overall — the registered-value caliber):
       BeL_peak   in [11.2, 16.2]  (paper 13.71 +/- 2.5)
       PoL_overall in [6.2, 11.2]  (paper  8.68 +/- 2.5)
  G2 Fig.8 light gb_eff (from artifacts/legacy_5g/results/paper_figures_results.pkl,
     p99 caliber: 100*(Prop_AoS - MCG_AoS)/MCG_AoS):
       light_beta   in [7.3, 13.3]  (paper 10.33 +/- 3.0)
       light_poisson in [3.3, 9.3]  (paper  6.34 +/- 3.0)
  G3 Fig.11/12 light PPO rising convergence (stage C log):
       Ep300_last10 > Ep100_last10 AND Ep300_last10 >= 0.95 * max(Ep)
       for BOTH light_beta and light_poisson
  G4 heavy zero-regression (agents untouched, physics unchanged):
     G4a Fig.6/7 heavy: BeH_peak in 110.56 +/- 0.5,
         PoH_overall in 46.46 +/- 0.5   (R76/R78 registered)
     G4b Fig.8 heavy gb_eff: heavy_beta in 13.53 +/- 0.3,
         heavy_poisson in 10.09 +/- 0.3 (R78 registered)
     G4c Fig.11/12 heavy PPO rising (same shape rule as G3)
  G5 fig9/10 zero impact: DECLARED — fig910 pipeline path has no
     _set_calibration_params call site (code-level verified
     2026-08-26, grep); not rerun.

ADOPT requires G1..G5 ALL PASS (then USER GATE -> R101).
Any FAIL -> revert production code + restore model backups,
register negative result. No criteria may be widened post hoc.

Run:    python archive/legacy_5g/tools/p101_adjudicate.py
Output: artifacts/legacy_5g/logs/p101_adjudication.json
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
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOG_678 = ROOT / "artifacts/legacy_5g/logs" / "p101_fig678_rerun.log"
LOG_1112 = ROOT / "artifacts/legacy_5g/logs" / "p101_fig1112_rerun.log"
PKL = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "p101_adjudication.json"

# Registered references (R76/R78)
REF = {"BeH_peak": 110.56, "PoH_overall": 46.46,
       "fig8_heavy_beta": 13.53, "fig8_heavy_poisson": 10.09}

SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
           "proposed_cqf", "proposed_aos_cqf"]


def parse_fig678(path: Path) -> dict:
    """Extract per-scenario [overall, peak] GB-vs-MCG from a fig678 log."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    # section header: 运行5G侧仿真 - light场景, 10000设备, beta分布
    pat = re.compile(
        r"运行5G侧仿真 - (\w+)场景, (\d+)设备, (\w+)分布(.*?)(?=运行5G侧仿真 |$)",
        re.S)
    for m in pat.finditer(text):
        scen, _n, dist, body = m.group(1), m.group(2), m.group(3), m.group(4)
        vals = [float(x) for x in
                re.findall(r"GB vs MCG提升: ([\d.-]+)%", body)]
        if len(vals) >= 2:
            out[f"{dist}_{scen}"] = {"overall": vals[0], "peak": vals[1]}
    return out


def fig8_gb_eff() -> dict:
    with open(PKL, "rb") as f:
        fig8 = pickle.load(f)["fig8"]
    out = {}
    for scen in ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]:
        s = fig8[scen]
        means = [float(sum(s[k]) / len(s[k])) for k in SCHEMES]
        mcg, prop = means[3], means[5]
        out[scen] = 100.0 * (prop - mcg) / mcg
    return out


def parse_ppo_curves(path: Path) -> dict:
    """Parse per-scenario PPO last-10 reward series from a training log.

    Handles both section markers: train_cmappo_aligned
    ('Training CMA-PPO: {dist}/{scen}') and fig11/12 in-run
    ('Training Fig. 11/12 curve: {scen}-{dist}').
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    sections = {}
    marks = list(re.finditer(
        r"(?:Training CMA-PPO: (\w+)/(\w+))|"
        r"(?:Training Fig\. 11/12 curve: (\w+)-(\w+))", text))
    for i, m in enumerate(marks):
        if m.group(1):  # dist/scen form
            dist, scen = m.group(1), m.group(2)
        else:           # scen-dist form
            scen, dist = m.group(3), m.group(4)
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end():end]
        eps = {int(a): float(b) for a, b in re.findall(
            r"(?<!DDQN )Episode (\d+)/\d+, Avg Reward \(last 10\): ([\d.-]+)",
            body)}
        # exclude DDQN lines: they start with 'DDQN Episode'
        ddqn = {int(a): float(b) for a, b in re.findall(
            r"DDQN Episode (\d+)/\d+, Avg Reward \(last 10\): ([\d.-]+)",
            body)}
        ppo = {}
        for a, b in re.findall(
                r"Episode (\d+)/\d+, Avg Reward \(last 10\): ([\d.-]+)", body):
            k, v = int(a), float(b)
            if k not in ddqn or ddqn[k] != v:
                ppo[k] = v
        sections[f"{dist}_{scen}"] = ppo
    return sections


def rising(eps: dict) -> bool:
    if 100 not in eps or 300 not in eps or not eps:
        return False
    return eps[300] > eps[100] and eps[300] >= 0.95 * max(eps.values())


def main() -> int:
    g678 = parse_fig678(LOG_678)
    gb = fig8_gb_eff()
    curves = parse_ppo_curves(LOG_1112)

    s = {"fig678": g678, "fig8_gb_eff": {k: round(v, 2) for k, v in gb.items()},
         "ppo_curves_1112": {k: {"ep100": v.get(100), "ep300": v.get(300),
                                 "max": max(v.values()) if v else None}
                             for k, v in curves.items()}}

    c = {}
    c["G1_fig67_light"] = (
        "beta_light" in g678
        and 11.2 <= g678["beta_light"]["peak"] <= 16.2
        and "poisson_light" in g678
        and 6.2 <= g678["poisson_light"]["overall"] <= 11.2)
    c["G2_fig8_light_gb_eff"] = (
        7.3 <= gb["light_beta"] <= 13.3
        and 3.3 <= gb["light_poisson"] <= 9.3)
    c["G3_fig1112_light_rising"] = (
        rising(curves.get("beta_light", {}))
        and rising(curves.get("poisson_light", {})))
    c["G4a_fig67_heavy"] = (
        "beta_heavy" in g678
        and abs(g678["beta_heavy"]["peak"] - REF["BeH_peak"]) <= 0.5
        and "poisson_heavy" in g678
        and abs(g678["poisson_heavy"]["overall"] - REF["PoH_overall"]) <= 0.5)
    c["G4b_fig8_heavy_gb_eff"] = (
        abs(gb["heavy_beta"] - REF["fig8_heavy_beta"]) <= 0.3
        and abs(gb["heavy_poisson"] - REF["fig8_heavy_poisson"]) <= 0.3)
    c["G4c_fig1112_heavy_rising"] = (
        rising(curves.get("beta_heavy", {}))
        and rising(curves.get("poisson_heavy", {})))
    c["G5_fig910_zero_impact_declared"] = True

    out = {"preregistration": "see archive/legacy_5g/tools/p101_adjudicate.py docstring "
                              "(committed before stage A)",
           "summary": s, "criteria": c,
           "ADOPT": all(c.values()),
           "generated_at": datetime.now().isoformat(timespec="seconds")}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))
    print("\n" + json.dumps(out["criteria"], indent=1))
    print(f"\nADOPT (pending user gate): {out['ADOPT']}")
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
