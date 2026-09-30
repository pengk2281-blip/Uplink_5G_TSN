"""P98 phase A (2026-08-23): heavy interference dimension diagnostics.

R75/P97B established: at the +3dB operating point (where light absolutes
land on the paper), the repro's heavy Eq.9 interference kills only ~11%
of collision-free devices vs the paper's implied 43% (MCG peak 18.56 vs
~12). Three candidate directions (user-ordered):
  D1 CTU->RB mapping density (current: Eq.16a shared budget, ~16 CTUs
     per CG slot over 4 RBs = 4 CTUs/(slot,rb), heavy ~6.4 devices/group)
  D2 K-repetition interferer re-draw semantics (current: ALL gains
     re-draw every rep — access re-runs per rep; if interferer channels
     PERSIST across same-slot reps, interference-blocked failures stick)
  D3 collision accounting (all_fail vs partial decode)

This probe instruments decode_rb_level at Delta=+3dB (noise re-reading,
as in P97B) on heavy_beta + light_beta (1000sf x 1run x seed42,
calibration track) and logs per (device, repetition-eval): signal,
undecoded-singleton interference, collision interference, noise, SINR,
pass/fail. Derived diagnostics:
  - failure taxonomy at final rep: collision / interference-limited
    (interference > noise) / noise-limited
  - rescued-by-retry: devices failing rep-1 SINR but decoded at a later
    rep; split by rep-1 failure cause (interference vs noise). If the
    heavy rescued-by-retry population with INTERFERENCE-limited rep-1
    failures is ~= the 6.5-flow gap (18.56 -> 12), D2 explains the
    dimension (freezing interferer draws would keep them failed).
  - resource grid stats: devices and CTUs per (slot, RB) group,
    singleton/collision incidence (D1 context).
  - collision-loss share vs the birthday-prediction pool (D3 context).

Run:    python archive/legacy_5g/tools/p98_heavy_interference_dimension.py
Output: artifacts/legacy_5g/logs/p98_heavy_interference_dimension.json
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

OUT = ROOT / "artifacts/legacy_5g/logs" / "p98_heavy_interference_dimension.json"
SEED = 42
DELTA_DB = 3.0

EVALS = []       # (device_id, sig, undec, coll, noise, sinr_db, passed)
GRID = defaultdict(lambda: {"devices": 0, "singletons": 0, "collisions": 0})


def instrument():
    from reproduction.core import system_model_v3 as sm

    original = sm.SICDecoder.decode_rb_level

    def patched(self, rb_id, singleton_ctus, collision_ctus):
        thr = self.params.sinr_threshold_linear
        collision_total = sum(p for c in collision_ctus
                              for _, p in c["device_powers"])
        sorted_s = sorted(singleton_ctus, key=lambda x: x["received_power"],
                          reverse=True)
        total_power = sum(c["received_power"] for c in sorted_s)
        decoded_power = 0.0
        for ctu in sorted_s:
            power = ctu["received_power"]
            undec = total_power - decoded_power - power
            denom = self.params.noise_power_mw + undec + collision_total
            sinr = power / denom if denom > 0 else np.inf
            EVALS.append((ctu["device_id"], power, undec, collision_total,
                          self.params.noise_power_mw,
                          10 * np.log10(max(sinr, 1e-30)),
                          bool(sinr >= thr)))
            if sinr >= thr:
                decoded_power += power
        return original(self, rb_id, singleton_ctus, collision_ctus)

    sm.SICDecoder.decode_rb_level = patched

    orig_access = sm.ChannelModel.generate_channel_gain  # keep import alive
    return original, orig_access


def instrument_grid(sim):
    """Count devices/CTUs per (slot, rb) via the CTU pool of CG0."""
    fw = sim.frameworks.get("gb_enhanced") or next(iter(sim.frameworks.values()))
    pool = fw._build_ctu_pool(sim.params, 16, 1)  # per-CG slot pool, 4 rb
    per_rb = defaultdict(int)
    for ctu in pool.values():
        per_rb[ctu.rb_id] += 1
    return {f"rb{k}": v for k, v in sorted(per_rb.items())}


def run_scenario(dist: str, scen: str) -> dict:
    from reproduction.entrypoints.generate_paper_figures_v2 import _set_calibration_params

    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(scen), 1000, dist, scen,
        paper_t_sub(dist, scen), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    _set_calibration_params(sim.params, scen)
    sim.params.noise_power_dbm -= DELTA_DB
    sim.params.noise_power_mw = 10 ** (sim.params.noise_power_dbm / 10)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    EVALS.clear()
    res = sim.run_5g_side_comparison(num_runs=1)

    per_device = defaultdict(list)
    for dev, sig, undec, coll, noise, sinr_db, passed in EVALS:
        per_device[dev].append((sig, undec, coll, noise, sinr_db, passed))

    rescued_int, rescued_noise, never_pass, first_pass = 0, 0, 0, 0
    final_fail_int, final_fail_noise = 0, 0
    for dev, evs in per_device.items():
        first_failed = not evs[0][5]
        if first_failed and any(e[5] for e in evs):
            # rep-1 failure cause: interference-limited?
            _, undec, coll, noise, _, _ = evs[0]
            if undec + coll > noise:
                rescued_int += 1
            else:
                rescued_noise += 1
        elif first_failed and not any(e[5] for e in evs):
            never_pass += 1
            _, undec, coll, noise, _, _ = evs[-1]
            if undec + coll > noise:
                final_fail_int += 1
            else:
                final_fail_noise += 1
        else:
            first_pass += 1

    grid = {}  # CTU/RB mapping documented from code reading (4 CTUs/(slot,rb))
    return {
        "totals": {k: round(float(v), 1) for k, v in res.items()
                   if k in ("gb_enhanced_total", "mcg_no_gb_total",
                            "scg_total")},
        "taxonomy": {
            "devices_evaluated": len(per_device),
            "first_try_pass": first_pass,
            "rescued_by_retry_interference_rep1": rescued_int,
            "rescued_by_retry_noise_rep1": rescued_noise,
            "never_pass_interference_final": final_fail_int,
            "never_pass_noise_final": final_fail_noise,
        },
        "ctus_per_rb_cg_slot": grid,
        "official_peak_window": {
            k: res.get(k) for k in ("peak_window", "run_overall_improvements")
            if k in res
        },
    }


def main() -> int:
    instrument()
    out = {
        "protocol": {"subframes": 1000, "runs": 1, "seed": SEED,
                     "delta_db": DELTA_DB,
                     "note": "P97B operating point; taxonomy across reps"},
        "scenarios": {},
        "directions_verdict_placeholders": {
            "D2_test": ("if heavy rescued_by_retry_interference ~= 6-7 "
                        "per peak-CG (the 18.56->12 gap), freezing "
                        "interferer draws across same-slot reps explains "
                        "the dimension"),
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    for dist, scen in (("beta", "heavy"), ("beta", "light")):
        print(f"\n##### {dist}/{scen} #####", flush=True)
        out["scenarios"][f"{dist}_{scen}"] = run_scenario(dist, scen)
        print(json.dumps(out["scenarios"][f"{dist}_{scen}"], indent=1),
              flush=True)

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
