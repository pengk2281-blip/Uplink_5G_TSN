"""P100 (2026-08-26): calibration-track LIGHT-side knob ablation ladder.

Question: after R76 (fc=2.5GHz unified), do the three light-side
scenario-adaptive calibration knobs (no paper basis, R59 era) still
earn their keep, or can the unfaithful surface be narrowed from
3 knobs to 1?

The three knobs (generate_paper_figures_v2._set_calibration_params,
light branch) vs the unified literal (fidelity) values:
  K1 gf_collision_mode: decode_strongest(+9dB margin) vs all_fail(0dB)
  K2 gb_failure_filter: all vs collision_only
  K3 gb_polling: 1.25 vs 4.0

Arms (static track, light scenarios only — heavy is already unified
across tracks; ladder removes one knob per step):
  A cal3   : K1=decode_strongest m=9, K2=all,       K3=1.25  (status quo)
  B cal2   : K1=all_fail m=0,        K2=all,       K3=1.25  (-K1)
  C lit+all: K1=all_fail m=0,        K2=all,       K3=4.0   (-K1 -K3)
  D lit0   : K1=all_fail m=0,        K2=collision_only, K3=4.0 (= fidelity)

Protocol: p97d discipline — seed 42 BEFORE make_sim (R67c lesson),
1000sf x 10 runs, static track, success_metric=deadline_satisfied.

WINDOW SEMANTICS (v2, corrected after _p100b_window_diagnostic):
  beta light arrivals PLATEAU at 20.0/subframe across a wide range
  (raw argmax=342, 25-tap smoothed argmax=354, official center=400 all
  inside the plateau); per-subframe GB/MCG ratio noise is huge
  (-3%..+36%), so window placement inside the plateau moves the metric
  by several pp. The OFFICIAL peak-window semantics (simulation_v4
  run_5g_side_comparison, matching every registered pipeline value
  like BeL 12.15/13.09) is: beta -> center = int(0.4*num_subframes)
  (theoretical Beta(3,4) mode), poisson -> center = argmax(mean
  flow_counts); window +/-5 subframes. The p97d-style smoothed-argmax
  window is kept as a secondary column (beL_window_p97dstyle) for
  continuity with the p97d probe; flow_counts is knob-independent, so
  all arms share IDENTICAL windows under either semantics — the
  ladder deltas are paired comparisons and remain valid.

External references (fc=2.5GHz era, official window):
  Arm A vs p97d static probe: BeL p97dstyle 11.95 / official ~12.15
  (pipeline r76_fig678_rerun), PoL overall 9.81 / pipeline 9.28
  Arm D vs fidelity pipeline: BeL official 13.09 / PoL overall 6.87
  (r76_fidelity_rerun; D cell confirmed BIT-IDENTICAL draws: overall
  6625/5953=11.28%, per-run values equal)

Pre-registered criteria (BEFORE running; evaluated on the OFFICIAL
window metrics, the paper-comparable caliber):
  X0 protocol consistency:
     |BeL_p97dstyle(A) - 11.95| <= 1.0 AND |PoL_ovr(A) - 9.81| <= 1.0
  C1 K1 (decode_strongest+9dB) removable:
     |PoL_ovr(B) - PoL_ovr(A)| <= 1.2 AND
     BeL_official(B) >= BeL_official(A) - 0.5 (expected to move
     TOWARD paper 13.71; tolerance for run noise)
  C2 K3 (polling=1.25) removable:
     PoL err degradation B->C <= 1.5pp AND BeL err degradation B->C
     <= 1.5pp
  C3 K2 (`all` filter carries the PoL compensation):
     |PoL err(C)| < |PoL err(D)|
  C4 Arm C viable single-knob light config:
     BeL_official(C) in [11.2, 16.2] AND PoL_ovr(C) in [6.2, 11.2]
     (+/-2.5pp around paper 13.71 / 8.68)

Decision semantics (user gate; probe does NOT touch production):
  C1 & C2 & C4 PASS  -> Arm C candidate (3 -> 1 knobs)
  C1 & C2 PASS only  -> Arm B candidate (3 -> 2 knobs)
  C1 FAIL            -> keep status quo, register findings

Run:    python archive/legacy_5g/tools/p100_calibration_knob_ablation.py
Output: artifacts/legacy_5g/logs/p100_calibration_knob_ablation.json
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

OUT = ROOT / "artifacts/legacy_5g/logs" / "p100_calibration_knob_ablation.json"
SEED = 42
RUNS = 10
PAPER = {"beta_light": 13.71, "poisson_light": 8.68}

ARMS = {
    "A_cal3": {"gf_collision_mode": "decode_strongest",
               "gf_collision_sinr_margin_db": 9.0,
               "gb_failure_filter": "all",
               "gb_polling_ctus_per_reserved_slot": 1.25},
    "B_cal2_no_K1": {"gf_collision_mode": "all_fail",
                     "gf_collision_sinr_margin_db": 0.0,
                     "gb_failure_filter": "all",
                     "gb_polling_ctus_per_reserved_slot": 1.25},
    "C_lit_plus_all": {"gf_collision_mode": "all_fail",
                       "gf_collision_sinr_margin_db": 0.0,
                       "gb_failure_filter": "all",
                       "gb_polling_ctus_per_reserved_slot": 4.0},
    "D_lit0_fidelity": {"gf_collision_mode": "all_fail",
                        "gf_collision_sinr_margin_db": 0.0,
                        "gb_failure_filter": "collision_only",
                        "gb_polling_ctus_per_reserved_slot": 4.0},
}
CASES = (("beta", "light"), ("poisson", "light"))


def run_cell(arm: str, dist: str, scen: str) -> dict:
    knobs = ARMS[arm]
    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(scen), 1000, dist, scen,
        paper_t_sub(dist, scen), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    sim.params.gb_sic_mode = "full_sic"  # unified since R68 (both tracks)
    for k, v in knobs.items():
        setattr(sim.params, k, v)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    res = sim.run_5g_side_comparison(num_runs=RUNS)
    raw = res if "gb_enhanced" in res else res.get("raw", res)

    def curve(key):
        a = np.asarray(raw[key], dtype=float)
        return a.mean(axis=0) if a.ndim == 2 else a

    gb, mcg, scg, fc = (curve("gb_enhanced"), curve("mcg_no_gb"),
                        curve("scg"), curve("flow_counts"))

    # OFFICIAL window semantics (simulation_v4 L1306-1318): beta center
    # = theoretical Beta(3,4) mode 0.4*N; poisson center = argmax(mean
    # flow_counts); width +/-5 (11 frames).
    if dist == "beta":
        pk_official = int(0.4 * 1000)
    else:
        pk_official = int(np.argmax(fc))
    wo = slice(max(pk_official - 5, 0), min(pk_official + 6, 1000))

    # p97d-style secondary window (25-tap smoothed argmax +/-5); identical
    # placement across arms because flow_counts is knob-independent.
    sm = np.convolve(fc, np.ones(25) / 25, mode="same")
    pk_sm = int(np.argmax(sm))
    ws = slice(max(pk_sm - 5, 0), pk_sm + 6)

    per_run_official = []
    gb2, mcg2 = np.asarray(raw["gb_enhanced"]), np.asarray(raw["mcg_no_gb"])
    for r in range(gb2.shape[0]):
        per_run_official.append((gb2[r][wo].mean() / mcg2[r][wo].mean() - 1) * 100)
    return {
        "knobs": {k: (v if isinstance(v, str) else float(v))
                  for k, v in knobs.items()},
        "official_window": {"center": pk_official,
                            "range": [wo.start, wo.stop - 1]},
        "window_abs": {"gb": round(float(gb[wo].mean()), 2),
                       "mcg": round(float(mcg[wo].mean()), 2),
                       "scg": round(float(scg[wo].mean()), 2)},
        "window_improvement_pct": {  # OFFICIAL caliber
            "gb_vs_mcg": round(float((gb[wo].mean() / mcg[wo].mean() - 1) * 100), 2),
            "gb_vs_scg": round(float((gb[wo].mean() / scg[wo].mean() - 1) * 100), 2),
            "per_run_std": round(float(np.std(per_run_official, ddof=1)), 2),
        },
        "window_improvement_pct_p97dstyle": {
            "center": pk_sm,
            "gb_vs_mcg": round(float((gb[ws].mean() / mcg[ws].mean() - 1) * 100), 2),
        },
        "overall_improvement_pct": {
            "gb_vs_mcg": round(float((gb.sum() / mcg.sum() - 1) * 100), 2),
            "gb_vs_scg": round(float((gb.sum() / scg.sum() - 1) * 100), 2),
        },
    }


def _key(arm: str, dist: str) -> str:
    return f"{arm}:{dist}_light"


def main() -> int:
    out = {"protocol": {"subframes": 1000, "runs": RUNS, "seed": SEED,
                        "track": "static",
                        "fc_ghz": 2.5,
                        "success_metric": "deadline_satisfied",
                        "window": ("OFFICIAL: beta center=0.4*N theoretical "
                                   "mode, poisson center=argmax(mean fc), "
                                   "+/-5 (simulation_v4 L1306-1318); "
                                   "secondary p97d-style smoothed-argmax "
                                   "kept for probe continuity"),
                        "scenario": "light only (heavy unified across tracks)"},
           'results': {}}
    for dist, scen in CASES:
        for arm in ARMS:
            print(f"\n##### {arm} / {dist}/{scen} #####", flush=True)
            out['results'][_key(arm, dist)] = run_cell(arm, dist, scen)
            print(json.dumps(out['results'][_key(arm, dist)]), flush=True)

    r = out['results']
    BeL = {a: r[_key(a, "beta")]["window_improvement_pct"]["gb_vs_mcg"]
           for a in ARMS}  # OFFICIAL window caliber
    BeL_sm = {a: r[_key(a, "beta")]["window_improvement_pct_p97dstyle"]["gb_vs_mcg"]
              for a in ARMS}  # p97d-style secondary
    PoL = {a: r[_key(a, "poisson")]["overall_improvement_pct"]["gb_vs_mcg"]
           for a in ARMS}
    err = lambda v, t: v - t
    out["summary"] = {
        "BeL_window_official": BeL,
        "BeL_window_p97dstyle": BeL_sm,
        "PoL_overall": PoL,
        "paper": PAPER,
        "errs_pp": {a: {"BeL_official": round(err(BeL[a], PAPER["beta_light"]), 2),
                        "PoL": round(err(PoL[a], PAPER["poisson_light"]), 2)}
                    for a in ARMS},
    }
    c = out["criteria"] = {}
    c["X0_protocol_consistency"] = (
        abs(BeL_sm["A_cal3"] - 11.95) <= 1.0 and abs(PoL["A_cal3"] - 9.81) <= 1.0)
    c["C1_K1_decode_strongest_removable"] = (
        abs(PoL["B_cal2_no_K1"] - PoL["A_cal3"]) <= 1.2
        and BeL["B_cal2_no_K1"] >= BeL["A_cal3"] - 0.5)
    c["C2_K3_polling_removable"] = (
        abs(err(PoL["C_lit_plus_all"], PAPER["poisson_light"])
            - err(PoL["B_cal2_no_K1"], PAPER["poisson_light"])) <= 1.5
        and abs(err(BeL["C_lit_plus_all"], PAPER["beta_light"])
                - err(BeL["B_cal2_no_K1"], PAPER["beta_light"])) <= 1.5)
    c["C3_K2_all_filter_carries_PoL"] = (
        abs(err(PoL["C_lit_plus_all"], PAPER["poisson_light"]))
        < abs(err(PoL["D_lit0_fidelity"], PAPER["poisson_light"])))
    c["C4_armC_viable_single_knob"] = (
        11.2 <= BeL["C_lit_plus_all"] <= 16.2
        and 6.2 <= PoL["C_lit_plus_all"] <= 11.2)
    out["generated_at"] = datetime.now().isoformat(timespec="seconds")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n" + json.dumps(out["summary"], indent=1))
    print("\n" + json.dumps(out["criteria"], indent=1))
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
