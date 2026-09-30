"""P100b diagnostic: reconcile the p100 probe's smoothed-argmax window with
the sim's internal peak window (raw argmax, e.g. 395-406 center #400).

P100 finding: D-arm beta_light reproduction is BIT-IDENTICAL to the R76
fidelity pipeline run (overall 6625/5953=11.28%, internal peak 13.09%,
per-run values identical) — so the sim is exact; only the probe's metric
extraction window differs. flow_counts is knob-independent (arrivals don't
depend on the knobs), so all four arms share the same window in p100 —
the ladder deltas are valid paired comparisons; the ABSOLUTE levels need
the official window.

This script re-runs ONE cell (D/beta_light, same seed => identical draws)
and prints: argmax(raw fc), argmax(25-tap smoothed fc), both windows, and
the improvement under both windowing choices.

Run:    python archive/legacy_5g/tools/_p100b_window_diagnostic.py
Output: console only (diagnostic, no registry impact)
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices

SEED = 42
RUNS = 10

KNOBS_D = {"gf_collision_mode": "all_fail",
           "gf_collision_sinr_margin_db": 0.0,
           "gb_failure_filter": "collision_only",
           "gb_polling_ctus_per_reserved_slot": 4.0}


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices("light"), 1000, "beta", "light",
        paper_t_sub("beta", "light"), DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    sim.params.gb_sic_mode = "full_sic"
    for k, v in KNOBS_D.items():
        setattr(sim.params, k, v)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    res = sim.run_5g_side_comparison(num_runs=RUNS)
    raw = res if "gb_enhanced" in res else res.get("raw", res)

    def curve(key):
        a = np.asarray(raw[key], dtype=float)
        return a.mean(axis=0) if a.ndim == 2 else a

    gb, mcg, fc = curve("gb_enhanced"), curve("mcg_no_gb"), curve("flow_counts")
    fc_runs = np.asarray(raw["flow_counts"])
    print(f"flow_counts shape: {fc_runs.shape}")

    pk_raw = int(np.argmax(fc))
    sm = np.convolve(fc, np.ones(25) / 25, mode="same")
    pk_sm = int(np.argmax(sm))
    print(f"argmax(raw fc)        = {pk_raw}  (fc={fc[pk_raw]:.2f})")
    print(f"argmax(25tap smoothed)= {pk_sm}  (sm={sm[pk_sm]:.3f}, fc={fc[pk_sm]:.2f})")
    print(f"fc near 395-406: {np.round(fc[393:409], 1)}")

    for name, pk in (("raw-argmax", pk_raw), ("smoothed-argmax", pk_sm)):
        w = slice(max(pk - 5, 0), pk + 6)
        r = (gb[w].mean() / mcg[w].mean() - 1) * 100
        print(f"window[{name}] = [{w.start},{w.stop - 1}] "
              f"gb={gb[w].mean():.2f} mcg={mcg[w].mean():.2f} -> {r:.2f}%")

    # official sim window from the R76 log: subframes 395-406
    w = slice(395, 407)
    r = (gb[w].mean() / mcg[w].mean() - 1) * 100
    print(f"window[official 395-406] gb={gb[w].mean():.2f} "
          f"mcg={mcg[w].mean():.2f} -> {r:.2f}%")

    # MCG/GB curves around the peak: how steep is the window sensitivity?
    print("\nper-subframe gb/mcg ratio 390..410:")
    for t in range(390, 411):
        m = mcg[t]
        print(f"  sf{t}: fc={fc[t]:5.1f} mcg={m:5.2f} gb={gb[t]:5.2f} "
              f"ratio={(gb[t] / m - 1) * 100 if m else float('nan'):6.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
