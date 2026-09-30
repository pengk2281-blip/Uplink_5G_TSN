"""P97 phase A (2026-08-22): empirical decomposition of light-side GF
'SINR' failures — WHY does the repro lose ~35% of light collision-free
devices while the paper's own absolute Fig.6(a) loses ~0%?

Context (R75/P96): heavy Beta absolutes MATCH the paper (MCG 12.38 vs
~12); light Beta absolutes are 0.64x (MCG 9.63 vs ~15). Eq.9 is
implemented LITERALLY (verified against paper L876-905: N^sc =
undecoded same-RB singleton powers, N^cc = ALL collision-CTU powers on
the RB, noise B_RB*N0). Dimension check: at 3.5GHz assumed carrier the
noise floor is negligible (SNR ~21dB even at 1km) — so light SINR
failures must be INTERFERENCE-driven, and the question is which term
blocks them across K-repetitions.

Method (no production-code change): monkeypatch
SICDecoder.decode_rb_level to log, per singleton evaluation,
(signal_mW, undecoded_singleton_interference_mW, collision_interference_
mw, noise_mW, passed). Aggregate over one full light_beta run (1000sf,
calibration-track config) and one heavy_beta run for contrast. Report
the FINAL-rep failure population: SINR margin distribution and the
interference composition, plus how many K-reps failures actually used.

Discriminating outcomes:
  D1 collision-power-dominated failures => Eq.9's N^cc term is what
     blocks light; the paper's ~0% loss implies their light regime
     somehow avoids it (semantic question for phase B, e.g. per-CTU
     orthogonality reading) — NOT an operating-point problem.
  D2 undecoded-singleton-dominated => SIC ordering/pairing question.
  D3 deep-fade/noise-dominated => genuine operating-point problem
     (carrier-frequency / noise re-reading).

Run:    python archive/legacy_5g/tools/p97_sinr_decomposition.py
Output: artifacts/legacy_5g/logs/p97_sinr_decomposition.json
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
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices

OUT = ROOT / "artifacts/legacy_5g/logs" / "p97_sinr_decomposition.json"
SEED = 42

LOG = []


def instrument_decoder():
    from reproduction.core import system_model_v3 as sm

    original = sm.SICDecoder.decode_rb_level

    def patched(self, rb_id, singleton_ctus, collision_ctus):
        collision_total = sum(p for c in collision_ctus
                              for _, p in c["device_powers"])
        sorted_s = sorted(singleton_ctus, key=lambda x: x["received_power"],
                          reverse=True)
        total_power = sum(c["received_power"] for c in sorted_s)
        decoded_power = 0.0
        for ctu in sorted_s:
            power = ctu["received_power"]
            undecoded = total_power - decoded_power - power
            interference = undecoded + collision_total
            sinr = (power / (self.params.noise_power_mw + interference)
                    if (self.params.noise_power_mw + interference) > 0 else np.inf)
            LOG.append({
                "sig_mw": power,
                "undecoded_mw": undecoded,
                "collision_mw": collision_total,
                "noise_mw": self.params.noise_power_mw,
                "sinr_db": 10 * np.log10(max(sinr, 1e-30)),
                "thr_db": 10 * np.log10(self.params.sinr_threshold_linear),
                "passed": sinr >= self.params.sinr_threshold_linear,
            })
            if sinr >= self.params.sinr_threshold_linear:
                decoded_power += power
        return original(self, rb_id, singleton_ctus, collision_ctus)

    sm.SICDecoder.decode_rb_level = patched
    return original


def run_scenario(scenario: str, distribution: str) -> dict:
    from reproduction.entrypoints.generate_paper_figures_v2 import _set_calibration_params

    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(scenario), 1000, distribution, scenario,
        paper_t_sub(distribution, scenario), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    _set_calibration_params(sim.params, scenario)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    LOG.clear()
    res = sim.run_5g_side_comparison(num_runs=1)
    evals = list(LOG)

    sig = np.array([e["sig_mw"] for e in evals])
    und = np.array([e["undecoded_mw"] for e in evals])
    col = np.array([e["collision_mw"] for e in evals])
    noi = np.full(len(evals), evals[0]["noise_mw"])
    sinr = np.array([e["sinr_db"] for e in evals])
    passed = np.array([e["passed"] for e in evals])

    denom = und + col + noi
    frac_col = np.divide(col, denom, out=np.zeros_like(denom),
                         where=denom > 0)
    frac_und = np.divide(und, denom, out=np.zeros_like(denom),
                         where=denom > 0)

    def q(a, p):
        return round(float(np.percentile(a, p)), 1) if len(a) else None

    failed = ~passed
    return {
        "scheme_totals": {k: round(float(v), 1) if isinstance(v, (int, float))
                          else None
                          for k, v in res.items()
                          if k in ("gb_enhanced_total", "mcg_no_gb_total",
                                   "scg_total")},
        "n_evaluations": len(evals),
        "pass_rate": round(float(passed.mean()), 4),
        "fail_sinr_db_quartiles": {
            "p10": q(sinr[failed], 10), "p50": q(sinr[failed], 50),
            "p90": q(sinr[failed], 90),
        },
        "fail_interference_composition": {
            "collision_frac_p50": q(frac_col[failed] * 100, 50),
            "undecoded_frac_p50": q(frac_und[failed] * 100, 50),
            "noise_frac_p50": q((100 - frac_col[failed] * 100
                                 - frac_und[failed] * 100), 50),
        },
        "fail_margin_below_thr_db": {
            "p50": q((sinr[failed] - evals[0]["thr_db"]), 50),
            "p90": q((sinr[failed] - evals[0]["thr_db"]), 90),
        },
        "passed_sig_dbm_p50": q(10 * np.log10(np.maximum(sig[passed], 1e-30)), 50)
        if passed.any() else None,
    }


def main() -> int:
    instrument_decoder()
    out = {
        "protocol": {
            "subframes": 1000, "runs": 1, "seed": SEED,
            "track": "calibration", "profile": DEFAULT_FIG67_ASSUMPTION_PROFILE,
            "instrumentation": "SICDecoder.decode_rb_level monkeypatch",
        },
        "scenarios": {},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    for scen, dist in (("light", "beta"), ("heavy", "beta")):
        print(f"\n########## {dist}/{scen} ##########", flush=True)
        out["scenarios"][f"{dist}_{scen}"] = run_scenario(scen, dist)
        print(json.dumps(out["scenarios"][f"{dist}_{scen}"], indent=1),
              flush=True)

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
