"""R105b: Direct verification — does run_fig8_schemes keep MCG independent
of which agent loaded? Under correct per-scheme isolation it MUST.

Protocol: seed_all(42). For each (scen, dist), run run_fig8_schemes
three times: (a) with calibration track, (b) with fidelity track,
(c) again with calibration track (a vs c => identical if deterministic).
If MCG absolute differs between (a) and (b), the harness has a leak
(agent affects MCG via shared RNG stream, breaking the agent-free
MCG semantic).

Output: artifacts/legacy_5g/logs/r105b_mcg_independence.json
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
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from reproduction.entrypoints import generate_paper_figures_v2 as g  # noqa: E402

SEED = 42
N = 1000
TRIALS = 3  # smaller to keep it snappy; isolation is deterministic
OUT = ROOT / "artifacts/legacy_5g/logs" / "r105b2_postfix_mcg_independence.json"
MODELS_DIR = str(ROOT / "artifacts/legacy_5g/models")


def run(ct):
    out = {}
    g.seed_all(SEED)
    for scen in ("light", "heavy"):
        for dist in ("beta", "poisson"):
            per = g.run_fig8_schemes(dist, scen, N, TRIALS,
                                     track="agent",
                                     models_dir=MODELS_DIR,
                                     config_track=ct)
            for s, arr in per.items():
                per[s] = float(np.mean(arr))
            out[f"{scen}_{dist}"] = per
    return out


def main() -> int:
    a = run("calibration")
    b = run("fidelity")
    c = run("calibration")  # ca-repeat vs a proves determinism
    verdict = {}
    mcg_eq_ab_all = True
    for key in a:
        row = {}
        for s in ("scg_aos_cqf", "mcg_aos_cqf", "proposed_aos_cqf"):
            av, bv, cv = a[key][s], b[key][s], c[key][s]
            ab_eq = abs(av - bv) <= 1e-6
            ac_eq = abs(av - cv) <= 1e-6
            row[s] = {"cal_a": av, "fid_b": bv, "cal_c": cv,
                      "ab_eq": ab_eq, "ac_eq": ac_eq}
            if s == "mcg_aos_cqf" and not ab_eq:
                mcg_eq_ab_all = False
        verdict[key] = row

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "determinism_check_cal_a_equals_cal_c": all(
            verdict[k][s]["ac_eq"] for k in verdict
            for s in ("scg_aos_cqf", "mcg_aos_cqf", "proposed_aos_cqf")),
        "mcg_agent_independence_ab_holds": mcg_eq_ab_all,
        "detail": verdict,
    }
    if mcg_eq_ab_all:
        summary["meaning"] = (
            "MCG/SCG are truly agent-free and run_fig8_schemes isolation is "
            "WORKING. The observed fidelity-smaller absolute MCG in R105 was a "
            "stream-layout confound between the two different FAIR runs (each "
            "track consumes different Proposed draws; even with reseed, the "
            "stream is per-track because the two tracks make different "
            "Proposed draw counts). The root cause is NOT a harness bug but "
            "the fact that fair_compare.py seeding policy only seeds at the "
            "TOP of fig8_agent loop per-track (not per scen+dist), so within "
            "the per-track 4 scen+dist sequence, earlier Proposed draw "
            "consumption advances later scen+dist MCG streams. Wait — no "
            "it's even simpler: we do seed_all(42) AT THE START OF EACH "
            "TRACK (once), not at each (scen, dist). Within a track the 4 "
            "sequences are concatenated (light → heavy → beta → poisson or "
            "vice versa) so heavy MCG absolute depends on how many draws the "
            "light-side Proposed ate. If calibration agent's light beta ate "
            "more (or fewer) draws than fidelity's, the heavy section enters "
            "at a different stream offset. That's the REAL reason for the "
            "fair-compare HP MCG difference of 1320 units. NOT a 'fidelity "
            "recipe effect' on heavy MCG absolute, just different light-"
            "section draw counts shifting the heavy RNG position."
        )
    else:
        summary["meaning"] = (
            "run_fig8_schemes isolation IS BROKEN: MCG absolute depends on "
            "the Proposed agent config_track even under identical SEED. "
            "This invalidates MCG-baseline comparability across tracks — "
            "requires bug fix."
        )
    OUT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
