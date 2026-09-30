"""P97 phase B (2026-08-22): SINR operating-point A/B sweep.

Phase A verdict (artifacts/legacy_5g/logs/p97_sinr_decomposition.json): light GF failures
are PURELY noise-limited (interference composition p50 = 100% noise,
fail margin p50 only -5.5dB, passed-signal median -130dBm vs noise
-132dBm); heavy failures are noise-dominated too (68.5%). The whole
system runs a few dB around the -3dB threshold. The paper's pattern
(light ~0% SINR loss, heavy ~43% interference-driven loss) implies a
higher operating point; the repro's heavy match is "right for the wrong
reason" (noise-limited, not interference-limited).

Knob semantics: reduce noise_power_dbm by Delta (a RE-READING of the
unpublished noise/constant combination; NOT a signal boost — the
interference-limited structure is preserved exactly, so any heavy rise
measures how much of heavy's loss is truly interference-driven).

Sweep: Delta in {0 (baseline), 3, 6, 9} dB x 4 scenarios (beta/poisson x
light/heavy), 1000sf x 1 run, seed 42 (same traffic across Delta),
calibration-track config, per-subframe curves + totals.

Pre-registered criteria (at the best Delta):
  C1 light_beta MCG smoothed peak in [13, 17]  (paper ~15)
  C2 heavy_beta MCG peak in [10, 14] AND GB peak in [21, 27] (stay 12/24)
  C3 beta light peak-window GB-vs-MCG improvement in [8, 20]% (paper
     13.71) AND beta heavy peak improvement >= +60% (paper ~100%)
  C4 report-only: poisson levels/ratios

Run:    python archive/legacy_5g/tools/p97b_operating_point_ab.py
Output: artifacts/legacy_5g/logs/p97b_operating_point_ab.json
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

OUT = ROOT / "artifacts/legacy_5g/logs" / "p97b_operating_point_ab.json"
SEED = 42
DELTAS = (0.0, 3.0, 6.0, 9.0)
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
    sim.params.noise_power_dbm = sim.params.noise_power_dbm - delta_db
    sim.params.noise_power_mw = 10 ** (sim.params.noise_power_dbm / 10)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    res = sim.run_5g_side_comparison(num_runs=1)
    raw = res if "gb_enhanced" in res else res.get("raw", res)

    def curve(key):
        a = np.asarray(raw[key], dtype=float)
        return a.mean(axis=0) if a.ndim == 2 else a

    gb, mcg, scg, fc = curve("gb_enhanced"), curve("mcg_no_gb"), \
        curve("scg"), curve("flow_counts")

    k = 25
    sm = lambda a: np.convolve(a, np.ones(k) / k, mode="same")
    gbs, mcgs, scgs = sm(gb), sm(mcg), sm(scg)
    # peak window = 11 subframes around the arrivals-hump max (paper 'at
    # the flow peak' reading, approximate probe version of the official
    # peak_window metric)
    pk = int(np.argmax(sm(fc)))
    w = slice(max(pk - 5, 0), pk + 6)
    return {
        "totals": {
            "gb": round(float(gb.sum()), 1),
            "mcg": round(float(mcg.sum()), 1),
            "scg": round(float(scg.sum()), 1),
        },
        "peaks_smoothed": {
            "gb": round(float(gbs.max()), 2),
            "mcg": round(float(mcgs.max()), 2),
            "scg": round(float(scgs.max()), 2),
        },
        "peak_window_improvement_pct": {
            "gb_vs_mcg": round(float((gb[w].mean() / mcg[w].mean() - 1) * 100), 1),
            "gb_vs_scg": round(float((gb[w].mean() / scg[w].mean() - 1) * 100), 1),
        },
        "overall_improvement_pct": {
            "gb_vs_mcg": round(float((gb.sum() / mcg.sum() - 1) * 100), 1),
            "gb_vs_scg": round(float((gb.sum() / scg.sum() - 1) * 100), 1),
        },
    }


def main() -> int:
    out = {"protocol": {"subframes": 1000, "runs": 1, "seed": SEED,
                        "deltas_db": list(DELTAS),
                        "knob": "noise_power_dbm -= delta (re-reading)"},
           'results': {}}
    for dist, scen in CASES:
        out['results'][f"{dist}_{scen}"] = {}
        for d in DELTAS:
            print(f"\n##### {dist}/{scen} delta={d}dB #####", flush=True)
            out['results'][f"{dist}_{scen}"][f"d{d}"] = run_case(dist, scen, d)
            print(json.dumps(out['results'][f"{dist}_{scen}"][f"d{d}"]),
                  flush=True)

    # criteria evaluated at each delta
    out["criteria"] = {}
    for d in DELTAS:
        bl = out['results']["beta_light"][f"d{d}"]
        bh = out['results']["beta_heavy"][f"d{d}"]
        out["criteria"][f"d{d}"] = {
            "C1_light_mcg_peak_13_17": 13 <= bl["peaks_smoothed"]["mcg"] <= 17,
            "C2_heavy_stays": (10 <= bh["peaks_smoothed"]["mcg"] <= 14
                               and 21 <= bh["peaks_smoothed"]["gb"] <= 27),
            "C3_ratios": (8 <= bl["peak_window_improvement_pct"]["gb_vs_mcg"] <= 20
                          and bh["peak_window_improvement_pct"]["gb_vs_mcg"] >= 60),
        }
        out["criteria"][f"d{d}"]["ALL"] = all(
            out["criteria"][f"d{d}"].values())

    out["generated_at"] = datetime.now().isoformat(timespec="seconds")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n" + json.dumps(out["criteria"], indent=1))
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
