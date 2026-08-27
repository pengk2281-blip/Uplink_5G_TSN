"""R105e Single-scenario, single-seed, per-track isolate probe.

Test: seed_all(42), then run run_fig8_schemes for ONLY heavy_poisson once
on calibration; seed_all(42), run run_fig8_schemes for ONLY
heavy_poisson once on fidelity. This eliminates ANY influence from
prior scenarios (LB/LP/HB) shifting the stream. If after the fix cal
MCG == fid MCG here, then the remaining difference in R105b full-4-scen
runs is from agent.draws shifting subsequent scenarios — but wait,
R105b already seeds per-track, so within each track the 4 scenarios
are sequential. The PROPER comparison between tracks for 4-scenario
sameness should seed ALL(42) at the start of EACH (scenario, dist)
pair. R105b.run() does NOT do that: it seeds once, appends 4 scen
consecutively inside. If calibration agent on light_beta ate 5 np draws
and fidelity ate 3 on light_beta, even after R105d fix per-sf, the
light_poisson fg.generate_flows sees different flow counts because the
fg internal state advanced differently in the two tracks during
light_beta subframes. Wait — NO, each RUN call creates a NEW fg per
scenario, so the fg IS independent.

Actually the bug is: `create_system()` is called inside run_fig8_schemes
once per scen×dist (since it's inside run_fig8_schemes). If create_system
draws any np.random draws, and those draws happen AFTER the agent.load
step for a previous scen×dist inside the same track, then streams drift.
No — each track is seeded ONCE at top of run(ct), then each scen×dist
inside does create_system+fg. So create_system draws the same number of
draws per scen×dist per track only if create_system always draws the
same number. We already proved params are equal between tracks, but
create_system internally: does it use np.random? If yes, and the
agent step in scen×dist#1 consumed different draws, then scen×dist#2's
create_system would start at different positions in cal vs fid tracks.

THIS is why R105b heavy_poisson differs even after my one-line fix: the
seed-once protocol across 4 scen×dist allows the *previous scen×dist's
agent draws* (different counts between cal vs fid) to shift the
*create_system & fg initialization* of later scen×dists, not just
scheme-side draws. The fix needs to seed ALL(42) BEFORE EACH scen×dist
ENTERING run_fig8_schemes, not once per run(ct) call.

Actually — simplest test: run ONLY heavy_poisson, no other scen, on
both tracks with per-call reseed. Should be identical MCG if per-sf
R105d fix is correct.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_paper_figures_v2 as g  # noqa: E402

OUT = ROOT / "logs" / "r105e_single_hp.json"
MODELS_DIR = str(ROOT / "models")


def one(ct):
    g.seed_all(42)
    per = g.run_fig8_schemes("poisson", "heavy", 1000, 3, track="agent",
                             models_dir=MODELS_DIR, config_track=ct)
    return {k: float(np.mean(v)) for k, v in per.items()}


def main() -> int:
    c, f = one("calibration"), one("fidelity")
    cells = {}
    mcg_eq = True
    for k in sorted(c):
        cv, fv = c[k], f[k]
        eq = abs(cv - fv) <= 1e-6
        if k == "mcg_aos_cqf":
            mcg_eq = eq
        cells[k] = {"cal": round(cv, 2), "fid": round(fv, 2),
                    "delta": round(cv - fv, 2), "eq": eq}
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"),
           "heavy_poisson_only_reseeded": cells,
           "MCG_agent_independent_HOLDS_now": mcg_eq,
           "if_true": "R105d per-sf fix works; R105b remaining cross-track diff = earlier scen×dists shifted fg/csystem initialization via different agent draw counts within a single seed_all.",
           "if_false": "R105d fix is still not sufficient; the per-subframe agent call still shifts something within even the first scen×dist.",
           }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
