"""E5-gating probe (direction A, R165 follow-up): GF SINR-failure flows into GB
eligibility — qualification A/B gate under blockage.

Pre-registered (write-before-run; gate verdicts):

  CONTEXT / WHY:
    - R154 (perturb B): 12 dB blockage drops GF/GB totals ~71-72%; the cliff
      is SINR-dominated (light_poisson gf_sinr_failed 520->2020, 3.9x) while
      collision counts stay flat. heavy_beta additionally shows GB success
      collapse 40%->11% (its GB candidates are ALL collision failures).
    - Production gb_failure_filter="collision_only" (R68e calibration) EXCLUDES
      gf_sinr_failed flows from GB entirely: in light_poisson 12dB, 2020 SINR
      failures get no retransmission. E5/R165 (chase) showed this is ALSO why
      cross-stage combining has no clean semantic entry point.
    - Direction A hypothesis: restoring Algorithm-1-literal qualification
      (failed flows -> GB, i.e. filter="all") rescues the 12 dB SINR-failure
      mass; the open question is 0 dB overreach (extra GB traffic could shift
      the verified anchors -> production semantics change).

  GATE JUDGEMENTS (pre-registered, evaluation-side only):
    - identity: filter=collision_only @0 dB must equal R154 baseline
      (artifacts/legacy_5g/logs/perturb_B_blockage.json) bit-for-bit in all 4 scenarios.
    - 12dB recovery: gb_total(all) vs gb_total(collision_only) relative gain;
      gate passes if >= 2 of 4 scenarios recover >= 30%.
    - 0dB overreach: gb_total(all) vs gb_total(collision_only) relative change
      <= 1% in all 4 scenarios (otherwise a blockage-conditioned qualification
      would be required -> scope decision, see verdict notes).

  Grid: 4 scenarios x gb_failure_filter {collision_only, all} x {0, 12} dB,
  300 sf x 1 run, seed_all(42) per cell, paper_public profile, static track,
  bs_decoded, paired randomness (same as R154/E5). Read-only probe: production
  code/pkl/models untouched; only params of the freshly-built sim are toggled.

Outputs: artifacts/legacy_5g/logs/perturb_E5_qual_gating.json
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.system_model_v3 import ChannelModel  # noqa: E402
from reproduction import fig67  # noqa: E402

SCENARIOS = [("light", "beta"), ("light", "poisson"),
             ("heavy", "beta"), ("heavy", "poisson")]
FILTERS = ["collision_only", "all"]
DB_GRID = [0.0, 12.0]
NUM_SUBFRAMES = 300
SEED = 42
RECOVERY_THRESHOLD = 0.30
OVERREACH_THRESHOLD = 0.01

R154_EVIDENCE = ROOT / "artifacts/legacy_5g/logs" / "perturb_B_blockage.json"
OUT_EVIDENCE = ROOT / "artifacts/legacy_5g/logs" / "perturb_E5_qual_gating.json"


def patched_path_loss_factory(original, l_extra_db: float):
    def patched(self, distance_km: float) -> float:
        gain = original(self, distance_km)
        return gain * (10 ** (-l_extra_db / 10.0))
    return patched


def run_cell(scenario: str, distribution: str, l_extra_db: float,
             gb_filter: str, original_pl) -> Dict:
    gp.seed_all(SEED)
    ChannelModel.calculate_path_loss = (
        original_pl if l_extra_db == 0.0
        else patched_path_loss_factory(original_pl, l_extra_db))
    try:
        sim = fig67.make_sim_from_profile(
            fig67.scenario_devices(scenario),
            NUM_SUBFRAMES, distribution, scenario,
            fig67.paper_t_sub(distribution, scenario),
            "paper_public",
        )
        sim.params.gb_failure_filter = gb_filter
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1, success_metric="bs_decoded",
                paired_framework_randomness=True)
        diag = {k: v for k, v in (results.get("diagnostics") or {}).items()
                if isinstance(v, (int, float))}
        gb_attempted = float(diag.get("gb_attempted", 0))
        cell = {
            "gb_total": float(results.get("gb_enhanced_total", 0)),
            "mcg_total": float(results.get("mcg_no_gb_total", 0)),
            "scg_total": float(results.get("scg_total", 0)),
            "gb_success_rate": (float(diag.get("gb_success", 0)) / gb_attempted
                                if gb_attempted > 0 else None),
            "diag": diag,
        }
        return cell
    finally:
        ChannelModel.calculate_path_loss = original_pl


def _bitwise_identical(a: Dict, b: Dict) -> bool:
    if a.get("gb_total") != b.get("gb_total"):
        return False
    if a.get("mcg_total") != b.get("mcg_total"):
        return False
    if a.get("scg_total") != b.get("scg_total"):
        return False
    da, db = a.get("diag", {}), b.get("diag", {})
    return all(da.get(k) == db.get(k) for k in set(da) | set(db))


def main() -> int:
    r154 = json.loads(R154_EVIDENCE.read_text(encoding="utf-8"))
    original_pl = ChannelModel.calculate_path_loss
    t0 = time.time()
    out_cells = {}
    identity = {"passed": True, "checks": []}
    for idx, (scn, dist) in enumerate(SCENARIOS):
        for gb_filter in FILTERS:
            for l_extra in DB_GRID:
                tag = f"{scn}_{dist}@{l_extra:g}dB/{gb_filter}"
                cell = run_cell(scn, dist, l_extra, gb_filter, original_pl)
                out_cells[tag] = cell
                rate = cell["gb_success_rate"]
                rate_str = "n/a" if rate is None else f"{rate:.4f}"
                run_idx = (idx * len(FILTERS) * len(DB_GRID)
                           + FILTERS.index(gb_filter) * len(DB_GRID)
                           + DB_GRID.index(l_extra) + 1)
                print(f"[{run_idx}/16] {tag}: "
                      f"gb {cell['gb_total']:.0f} mcg {cell['mcg_total']:.0f} "
                      f"rate={rate_str} | sinr_f {cell['diag'].get('gf_sinr_failed', 0)} "
                      f"cand {cell['diag'].get('gb_candidate_failed', 0)} "
                      f"att {cell['diag'].get('gb_attempted', 0)}", flush=True)
                if l_extra == 0.0 and gb_filter == "collision_only":
                    anchor = r154.get(f"{scn}_{dist}", {}).get("0.0", {})
                    bit = _bitwise_identical(cell, anchor)
                    identity["checks"].append({
                        "cell": tag, "anchor": f"{scn}_{dist}/0.0",
                        "bitwise_identical": bit})
                    if not bit:
                        identity["passed"] = False

    # gate tables
    recovery = {}
    overreach = {}
    for scn, dist in SCENARIOS:
        key = f"{scn}_{dist}"
        co12 = out_cells[f"{key}@12dB/collision_only"]["gb_total"]
        al12 = out_cells[f"{key}@12dB/all"]["gb_total"]
        co0 = out_cells[f"{key}@0dB/collision_only"]["gb_total"]
        al0 = out_cells[f"{key}@0dB/all"]["gb_total"]
        recovery[key] = {"co_12dB": co12, "all_12dB": al12,
                         "rel_gain": (al12 / co12 - 1.0) if co12 else None}
        overreach[key] = {"co_0dB": co0, "all_0dB": al0,
                          "rel_change": (al0 / co0 - 1.0) if co0 else None}

    n_rec = sum(1 for v in recovery.values()
                if v["rel_gain"] is not None and v["rel_gain"] >= RECOVERY_THRESHOLD)
    n_over = sum(1 for v in overreach.values()
                 if v["rel_change"] is not None and abs(v["rel_change"]) > OVERREACH_THRESHOLD)
    elapsed = time.time() - t0
    out = {
        "probe": "perturb_e5_qual_gating",
        "design": "direction A after R165: gb_failure_filter all vs collision_only",
        "grid": {"scenarios": SCENARIOS, "filters": FILTERS, "db": DB_GRID},
        "elapsed_s": round(elapsed, 1),
        "identity": identity,
        "recovery_12dB": recovery,
        "overreach_0dB": overreach,
        "gates": {
            "recovery_gain_ge_30pct_scenarios": n_rec,
            "overreach_gt_1pct_scenarios": n_over,
            "identity_passed": identity["passed"],
        },
    }
    OUT_EVIDENCE.write_text(json.dumps(out, indent=1, default=str),
                            encoding="utf-8")

    print(f"\nidentity: {'PASS' if identity['passed'] else 'FAIL'} "
          f"({len(identity['checks'])} checks vs R154)", flush=True)
    print("12dB recovery (all vs collision_only):", flush=True)
    for k, v in recovery.items():
        g = v["rel_gain"]
        print(f"  {k}: {v['co_12dB']:.0f} -> {v['all_12dB']:.0f} "
              f"({g * 100:+.1f}%)" if g is not None else f"  {k}: n/a", flush=True)
    print("0dB overreach (all vs collision_only):", flush=True)
    for k, v in overreach.items():
        c = v["rel_change"]
        print(f"  {k}: {v['co_0dB']:.0f} -> {v['all_0dB']:.0f} "
              f"({c * 100:+.3f}%)" if c is not None else f"  {k}: n/a", flush=True)
    verdict = []
    if not identity["passed"]:
        verdict.append("identity FAIL -> probe invalid")
    if n_rec >= 2:
        verdict.append("12dB gate PASS (>=2/4 scenarios recover >=30%)")
    else:
        verdict.append(f"12dB gate FAIL ({n_rec}/4 >=30%)")
    if n_over == 0:
        verdict.append("0dB gate PASS (no scenario >1% overreach)")
    else:
        verdict.append(f"0dB gate FAIL ({n_over}/4 scenarios >1% overreach -> "
                       "blockage-conditioned qualification required)")
    print("verdict: " + " | ".join(verdict), flush=True)
    print(f"evidence -> {OUT_EVIDENCE}", flush=True)
    return 0 if identity["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
