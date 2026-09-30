"""P97d (2026-08-24): 10-run FULL CONFIRM of the operating point, option
(a) selected by the user, implemented via the PRODUCTION mechanism.

Mechanism: the ONLY unpublished constant in the operating point is the
carrier frequency (system_model_v3: carrier_frequency_ghz = 3.5
"assumed (paper does not publish fc)"). Revising the assumption to
2.5 GHz — NR band n41, the standard IIoT / private-5G deployment band
matching the paper's scenario — shifts every received power by
20*log10(3.5/2.5) = +2.94dB, matching the analytic Delta=3 from P97A's
fail-margin analysis and P97B/c's absolute calibration. Table III values
(P=23dBm, N0=-132dBm, eta=4, gamma_th=-3dB) all stay LITERAL.

Arms: fc2.5 only (40 runs: 4 scenarios x 10 runs x 1000sf x seed42).
Baselines for comparison: production d0 ratios (official 10-run) and
P97c noise-d3 3-run windows.

Pre-registered acceptance (user pre-accepted the two noise-level
near-misses in C1/C2; the confirm guards against NEW regressions):
  C3 BeL window improvement in [8, 20]%   (paper 13.71)
  C4 PoL overall in [4, 14]% / PoH in [30, 50]%  (8.68 / 40.13)
  G1 BeH window improvement >= +60%       (paper ~100)
  G2 no NEW band violation: heavy MCG window in [9.5, 15],
     heavy GB in [20, 29] (the P97c near-miss margins +-2)
  G3 light MCG window >= 12 (P97c 12.79 - noise)
PASS => adopt fc=2.5GHz as the carrier-frequency assumption.

Run:    python archive/legacy_5g/tools/p97d_operating_point_10run_confirm.py
Output: artifacts/legacy_5g/logs/p97d_operating_point_10run_confirm.json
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

OUT = ROOT / "artifacts/legacy_5g/logs" / "p97d_operating_point_10run_confirm.json"
SEED = 42
RUNS = 10
FC_GHZ = 2.5
CASES = (("beta", "light"), ("beta", "heavy"),
         ("poisson", "light"), ("poisson", "heavy"))


def patch_carrier():
    from reproduction.core import system_model_v3 as sm

    orig = sm.SystemParameters.__init__

    def patched(self, *a, **kw):
        orig(self, *a, **kw)
        self.carrier_frequency_ghz = FC_GHZ
        self.carrier_wavelength_m = 3e8 / (FC_GHZ * 1e9)

    sm.SystemParameters.__init__ = patched
    return orig


def run_case(dist: str, scen: str) -> dict:
    from reproduction.entrypoints.generate_paper_figures_v2 import _set_calibration_params

    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(scen), 1000, dist, scen,
        paper_t_sub(dist, scen), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    _set_calibration_params(sim.params, scen)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    res = sim.run_5g_side_comparison(num_runs=RUNS)
    raw = res if "gb_enhanced" in res else res.get("raw", res)

    def curve(key):
        a = np.asarray(raw[key], dtype=float)
        return a.mean(axis=0) if a.ndim == 2 else a

    gb, mcg, scg, fc = (curve("gb_enhanced"), curve("mcg_no_gb"),
                        curve("scg"), curve("flow_counts"))
    sm = np.convolve(fc, np.ones(25) / 25, mode="same")
    pk = int(np.argmax(sm))
    w = slice(max(pk - 5, 0), pk + 6)
    # per-run window improvements for stability
    per_run = []
    gb2, mcg2 = np.asarray(raw["gb_enhanced"]), np.asarray(raw["mcg_no_gb"])
    for r in range(gb2.shape[0]):
        per_run.append((gb2[r][w].mean() / mcg2[r][w].mean() - 1) * 100)
    return {
        "window_abs": {"gb": round(float(gb[w].mean()), 2),
                       "mcg": round(float(mcg[w].mean()), 2),
                       "scg": round(float(scg[w].mean()), 2)},
        "window_improvement_pct": {
            "gb_vs_mcg": round(float((gb[w].mean() / mcg[w].mean() - 1) * 100), 2),
            "gb_vs_scg": round(float((gb[w].mean() / scg[w].mean() - 1) * 100), 2),
            "per_run_std": round(float(np.std(per_run, ddof=1)), 2),
        },
        "overall_improvement_pct": {
            "gb_vs_mcg": round(float((gb.sum() / mcg.sum() - 1) * 100), 2),
            "gb_vs_scg": round(float((gb.sum() / scg.sum() - 1) * 100), 2),
        },
    }


def main() -> int:
    patch_carrier()
    out = {"protocol": {"subframes": 1000, "runs": RUNS, "seed": SEED,
                        "mechanism": f"carrier_frequency_ghz = {FC_GHZ} "
                                     "(NR n41; +2.94dB vs 3.5GHz)"},
           'results': {}}
    for dist, scen in CASES:
        print(f"\n##### {dist}/{scen} fc={FC_GHZ}GHz #####", flush=True)
        out['results'][f"{dist}_{scen}"] = run_case(dist, scen)
        print(json.dumps(out['results'][f"{dist}_{scen}"]), flush=True)

    bl = out['results']["beta_light"]
    bh = out['results']["beta_heavy"]
    pl = out['results']["poisson_light"]
    ph = out['results']["poisson_heavy"]
    out["criteria"] = {
        "C3_BeL_8_20": 8 <= bl["window_improvement_pct"]["gb_vs_mcg"] <= 20,
        "C4_PoL_4_14_PoH_30_50": (
            4 <= pl["overall_improvement_pct"]["gb_vs_mcg"] <= 14
            and 30 <= ph["overall_improvement_pct"]["gb_vs_mcg"] <= 50),
        "G1_BeH_ge60": bh["window_improvement_pct"]["gb_vs_mcg"] >= 60,
        "G2_heavy_mcg_9.5_15_gb_20_29": (
            9.5 <= bh["window_abs"]["mcg"] <= 15
            and 20 <= bh["window_abs"]["gb"] <= 29),
        "G3_light_mcg_ge12": bl["window_abs"]["mcg"] >= 12,
    }
    out["criteria"]["ADOPT"] = all(out["criteria"].values())
    out["generated_at"] = datetime.now().isoformat(timespec="seconds")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n" + json.dumps(out["criteria"], indent=1))
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
