"""P97c (2026-08-23): CONFIRM probe — Delta=+3dB operating point under
the OFFICIAL production metrics (3-run screening).

P98 phase A overturned P97 phase B's C2 verdict: at Delta=+3dB the
official PEAK-WINDOW-MEAN metric gives heavy MCG=11.5 / GB=25.6 /
improvement +122% — matching the paper (~12/~24/~100%); P97B's "18.56"
was a single-run smoothed-MAX artifact (heavy per-subframe variance is
10-70%). Light at the same point: MCG ~13.8 (paper ~15), window
improvement 12.2% (paper 13.71%), light interference deaths 11/6163
(~0%, paper-like).

This probe re-runs the Delta in {0, 3} x 4 scenarios with 3 runs and
evaluates the PRODUCTION-style metrics:
  - beta: peak-window mean improvement (window = peak_subframe +-5,
    the paper_peak reading used for BeL/BeH)
  - poisson: overall improvement (PoL/PoH reading)
  - absolute peak-window means for the P96 comparison
Pre-registered (screening) criteria at Delta=3:
  C1 light_beta MCG window mean in [13, 17]
  C2 heavy_beta MCG in [10, 14] AND GB in [21, 27]
  C3 BeL window improvement in [8, 20]% AND BeH >= +60%
  C4 PoL overall in [4, 14]% AND PoH in [30, 50]%
PASS => recommend full 10-run confirm + user adoption gate.

Run:    python archive/legacy_5g/tools/p97c_operating_point_confirm.py
Output: artifacts/legacy_5g/logs/p97c_operating_point_confirm.json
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
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices

OUT = ROOT / "artifacts/legacy_5g/logs" / "p97c_operating_point_confirm.json"
SEED = 42
RUNS = 3
DELTAS = (0.0, 3.0)
CASES = (("beta", "light"), ("beta", "heavy"),
         ("poisson", "light"), ("poisson", "heavy"))


def run_case(dist: str, scen: str, delta_db: float) -> dict:
    from reproduction.entrypoints.generate_paper_figures_v2 import _set_calibration_params

    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(scen), 1000, dist, scen,
        paper_t_sub(dist, scen), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    _set_calibration_params(sim.params, scen)
    sim.params.noise_power_dbm -= delta_db
    sim.params.noise_power_mw = 10 ** (sim.params.noise_power_dbm / 10)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    res = sim.run_5g_side_comparison(num_runs=RUNS)
    raw = res if "gb_enhanced" in res else res.get("raw", res)

    def curve(key):
        a = np.asarray(raw[key], dtype=float)
        return a.mean(axis=0) if a.ndim == 2 else a

    gb, mcg, scg, fc = (curve("gb_enhanced"), curve("mcg_no_gb"),
                        curve("scg"), curve("flow_counts"))
    # official-style peak window from the arrivals hump (peak_subframe)
    k = 25
    sm = np.convolve(fc, np.ones(k) / k, mode="same")
    pk = int(np.argmax(sm))
    w = slice(max(pk - 5, 0), pk + 6)
    return {
        "window_abs": {
            "gb": round(float(gb[w].mean()), 2),
            "mcg": round(float(mcg[w].mean()), 2),
            "scg": round(float(scg[w].mean()), 2),
        },
        "window_improvement_pct": {
            "gb_vs_mcg": round(float((gb[w].mean() / mcg[w].mean() - 1) * 100), 2),
            "gb_vs_scg": round(float((gb[w].mean() / scg[w].mean() - 1) * 100), 2),
        },
        "overall_improvement_pct": {
            "gb_vs_mcg": round(float((gb.sum() / mcg.sum() - 1) * 100), 2),
            "gb_vs_scg": round(float((gb.sum() / scg.sum() - 1) * 100), 2),
        },
        "totals": {"gb": round(float(gb.sum()), 0), "mcg": round(float(mcg.sum()), 0)},
    }


def main() -> int:
    out = {"protocol": {"subframes": 1000, "runs": RUNS, "seed": SEED,
                        "metric": "official-style peak-window mean / overall"},
           'results': {}, "criteria": {}}
    for dist, scen in CASES:
        out['results'][f"{dist}_{scen}"] = {}
        for d in DELTAS:
            print(f"\n##### {dist}/{scen} delta={d} #####", flush=True)
            out['results'][f"{dist}_{scen}"][f"d{d}"] = run_case(dist, scen, d)
            print(json.dumps(out['results'][f"{dist}_{scen}"][f"d{d}"]),
                  flush=True)

    bl = out['results']["beta_light"]["d3.0"]
    bh = out['results']["beta_heavy"]["d3.0"]
    pl = out['results']["poisson_light"]["d3.0"]
    ph = out['results']["poisson_heavy"]["d3.0"]
    out["criteria"]["d3"] = {
        "C1_light_mcg_13_17": 13 <= bl["window_abs"]["mcg"] <= 17,
        "C2_heavy_mcg_10_14_gb_21_27": (10 <= bh["window_abs"]["mcg"] <= 14
                                        and 21 <= bh["window_abs"]["gb"] <= 27),
        "C3_BeL_8_20_BeH_ge60": (
            8 <= bl["window_improvement_pct"]["gb_vs_mcg"] <= 20
            and bh["window_improvement_pct"]["gb_vs_mcg"] >= 60),
        "C4_PoL_4_14_PoH_30_50": (
            4 <= pl["overall_improvement_pct"]["gb_vs_mcg"] <= 14
            and 30 <= ph["overall_improvement_pct"]["gb_vs_mcg"] <= 50),
    }
    out["criteria"]["d3"]["ALL"] = all(out["criteria"]["d3"].values())
    out["generated_at"] = datetime.now().isoformat(timespec="seconds")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n" + json.dumps(out["criteria"], indent=1))
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
