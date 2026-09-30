"""R102 fair head-to-head: calibration vs fidelity in ONE script execution.

Goal: give a zero-ambiguity answer to the user's question: "currently
where do the two tracks differ, and why is the gap still large?"

Design (R102 section isolation means process composition does NOT affect
registered values, so side-by-side in one process is valid):
  1. fig6/7 static: run BOTH tracks (apply_track_params) with the SAME
     make_sim construction by forcing two independent seeded constructions
     (seed_all(args.seed) each time per track). fig6/7 static is
     PHYSICS-ONLY — no RL agent.
  2. fig8 agent: run BOTH tracks via run_fig8_schemes with track='agent'
     and the respective config_track. This uses the already-trained
     artifacts/legacy_5g/models/*.pt vs artifacts/legacy_5g/models/*_fidelity.pt — at equal physics.
  3. fig11/12 convergence: run BOTH tracks via run_training_curves for
     the 4 scenarios. Heavy takes long (~3.5h) so by default this script
     ONLY steps 1+2 (<=15 min). Set envvar DO_TRAINING=1 for step 3.
Outputs:
  - artifacts/legacy_5g/results/r102_fair_compare.pkl
  - artifacts/legacy_5g/logs/r102_fair_compare.json (metrics summary)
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
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as g  # noqa: E402

OUT_PKL = ROOT / "artifacts/legacy_5g/results" / "r102_fair_compare.pkl"
OUT_JSON = ROOT / "artifacts/legacy_5g/logs" / "r102_fair_compare.json"

MODELS_DIR = str(ROOT / "artifacts/legacy_5g/models")
DEFAULT_FIG67_PROFILE = g.DEFAULT_FIG67_ASSUMPTION_PROFILE
N_SUBFRAMES = 1000
TSN_TRIALS = 10
SEED = 42


def gb_metrics_from_5g_side(dist_section):
    """fig6/7 caliber per distribution: beta peak 0.4*N, poisson argmax."""
    dist = dist_section["_dist"]
    out = {}
    for scen in ("light", "heavy"):
        d = dist_section[scen]
        gb = np.asarray(d["gb_enhanced"], dtype=float)
        mcg = np.asarray(d["mcg_no_gb"], dtype=float)
        fc = np.asarray(d["flow_counts"], dtype=float)
        pk = int(0.4 * len(fc)) if dist == "beta" else int(np.argmax(fc))
        w = slice(max(pk - 5, 0), min(pk + 6, len(fc)))
        out[scen] = {
            "peak_gb_mcg": round(float(100.0 * (gb[w].mean() - mcg[w].mean()) / mcg[w].mean()), 2),
            "overall_gb_mcg": round(float(100.0 * (gb.mean() - mcg.mean()) / mcg.mean()), 2),
        }
    return out


def gb_eff(per_scheme_means):
    mcg = per_scheme_means["mcg_aos_cqf"]
    prop = per_scheme_means["proposed_aos_cqf"]
    return 100.0 * (prop - mcg) / mcg


def run_fig6_7_all(config_track: str, track: str = "static"):
    """Emulates fig6+7 blocks of build_result_package: for each
    distribution/scenario, seed_all(42) BEFORE per-(dist,scen) call — i.e.
    same composition as build_result_package under R102 isolation: each
    (dist, scen) is independently seeded. That's how the registered
    values are produced, so this apples-to-apples protocol is correct."""
    out = {}
    for dist in ("beta", "poisson"):
        out[dist] = {"_dist": dist}
        for scen in ("light", "heavy"):
            g.seed_all(SEED)
            out[dist][scen] = g.run_5g_for_figure(
                dist, scen, N_SUBFRAMES, TSN_TRIALS,
                fig67_assumption_profile=DEFAULT_FIG67_PROFILE,
                track=track,
                models_dir=MODELS_DIR,
                config_track=config_track,
            )
    return out


def main() -> int:
    DO_TRAINING = os.environ.get("DO_TRAINING", "0") == "1"
    pkg: dict = {"meta": {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_subframes": N_SUBFRAMES,
        "tsn_trials": TSN_TRIALS,
        "seed": SEED,
        "ran_fig1112_training": DO_TRAINING,
    }}

    # 1) fig6/7 static (two independent figure-level runs per track)
    print("[1/3] fig6/7 static calibration…", flush=True)
    cal_static = run_fig6_7_all("calibration", track="static")
    print("[1/3] fig6/7 static fidelity…", flush=True)
    fid_static = run_fig6_7_all("fidelity", track="static")
    pkg["fig6_7_static"] = {"calibration": cal_static, "fidelity": fid_static}

    # 2) fig8 agent (R102 section isolation: reseed before each track,
    #    so both see the same stream prefix at fig8 entry)
    pkg["fig8_agent"] = {}
    for ct in ("calibration", "fidelity"):
        g.seed_all(SEED)
        per_scenario = {}
        for scen in ("light", "heavy"):
            for dist in ("beta", "poisson"):
                per = g.run_fig8_schemes(dist, scen, N_SUBFRAMES,
                                         TSN_TRIALS, track="agent",
                                         config_track=ct)
                means = {k: float(np.mean(v)) for k, v in per.items()}
                per_scenario[f"{scen}_{dist}"] = means
        pkg["fig8_agent"][ct] = per_scenario
        print(f"[2/3] fig8 {ct}: "
              + ", ".join(f"{k}={gb_eff(v):.2f}%"
                          for k, v in per_scenario.items()), flush=True)

    # 3) fig11/12 in-run training (opt-in, ~7h)
    if DO_TRAINING:
        pkg["fig11_12"] = {}
        for scen, fig in (("light", 11), ("heavy", 12)):
            pkg["fig11_12"][scen] = {}
            for ct in ("calibration", "fidelity"):
                g.seed_all(SEED)
                print(f"[3/3] fig{fig} {ct}…", flush=True)
                curves = g.run_training_curves(
                    scenario=scen,
                    num_subframes=N_SUBFRAMES,
                    train_episodes=300,
                    train_eval_runs=TSN_TRIALS,
                    config_track=ct,
                )
                # agent objects are not comparable; drop them for storage
                clean = {}
                for dist in ("beta", "poisson"):
                    c = curves[dist]
                    clean[dist] = {
                        "cmappo_rewards": list(map(float, c["cmappo_rewards"])),
                        "ddqn_rewards": list(map(float, c["ddqn_rewards"])),
                    }
                pkg["fig11_12"][scen][ct] = clean

    # ===== build JSON summary =====
    def fig8_row(ct, key):
        m = pkg["fig8_agent"][ct][key]
        return round(float(gb_eff(m)), 2)

    summary = {"fig6_7_static": {}, "fig8_agent_gb_eff_pp": {},
               "fig11_12": {}}
    for dist in ("beta", "poisson"):
        c = gb_metrics_from_5g_side({"_dist": dist, **cal_static[dist]})
        f = gb_metrics_from_5g_side({"_dist": dist, **fid_static[dist]})
        diff = {}
        for scen in c:
            for m in c[scen]:
                diff[f"{scen}_{m}_delta"] = round(c[scen][m] - f[scen][m], 2)
        # check bit-level equalities
        bit = {}
        for scen in ("light", "heavy"):
            for k in ("flow_counts", "mcg_no_gb", "gb_enhanced", "scg"):
                eq = np.array_equal(np.asarray(cal_static[dist][scen][k]),
                                    np.asarray(fid_static[dist][scen][k]))
                bit[f"{scen}_{k}_eq"] = bool(eq)
        summary["fig6_7_static"][dist] = {
            "calibration": c, "fidelity": f, "delta": diff, "bit_equal": bit}

    for key in ("light_beta", "light_poisson", "heavy_beta", "heavy_poisson"):
        cv, fv = fig8_row("calibration", key), fig8_row("fidelity", key)
        summary["fig8_agent_gb_eff_pp"][key] = {
            "calibration": cv, "fidelity": fv,
            "delta_cal_minus_fid": round(cv - fv, 2)}

    if DO_TRAINING:
        for scen in ("light", "heavy"):
            for dist in ("beta", "poisson"):
                row = {}
                for ct in ("calibration", "fidelity"):
                    r = np.asarray(pkg["fig11_12"][scen][ct][dist]["cmappo_rewards"])
                    d = np.asarray(pkg["fig11_12"][scen][ct][dist]["ddqn_rewards"])
                    ep100 = float(r[90:100].mean()) if len(r) >= 100 else None
                    ep300 = float(r[-10:].mean()) if len(r) >= 300 else None
                    ddqn300 = float(d[-10:].mean()) if len(d) >= 300 else None
                    row[ct] = {
                        "ep100_last10": round(ep100, 1) if ep100 else None,
                        "ep300_last10": round(ep300, 1) if ep300 else None,
                        "cmappo_max": round(float(r.max()), 1),
                        "ddqn_ep300_last10": round(ddqn300, 1) if ddqn300 else None,
                    }
                summary["fig11_12"][f"{scen}_{dist}"] = row

    OUT_PKL.write_bytes(pickle.dumps(pkg))
    OUT_JSON.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n==== SUMMARY ====\n" + json.dumps(summary, indent=1))
    print(f"\nsaved pkl {OUT_PKL}")
    print(f"saved json {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
