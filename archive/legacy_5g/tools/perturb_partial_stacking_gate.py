# -*- coding: utf-8 -*-
"""R204 (2026-09-14): two-layer stacking under PARTIAL arrival-balance
deployment (ABP/DBP coverage x f-EDF gateway ordering) — eval-only,
pre-registered.

BACKGROUND: R183 established that the arrival-balanced family's repair is
monotone and saturating in the deployed fraction c (family-wide floor
c* = 0.5 vs the fully deployed SRp incumbent; capture at c = 0.5 is
0.79-0.83 of the full span).  R189 S3 established that the f-EDF gateway
ordering composes with FULLY deployed ABP (+702+-28 / +696+-39 e2e at
phi=0.75) and that the ordering lever scales with gateway INFLOW, not
phase: the same rule gains only +221/+206 under alignment because most
aligned flows die at the 5G stage and never reach the bridge.  The
deployment reviewer asks the joint question: does the gateway layer still
pay when the arrival layer is only partially rolled out, and how much of
the full two-layer repair survives a half roll-out?

MECHANISM PREDICTION (written BEFORE running): the f-EDF gain scales with
the bridge inflow, which grows with c (R183 balance4 G0 e2e means at
phi=0.75: 2851 -> 4297 -> 4576 -> 4645 for c = 0/0.5/0.75/1.0).  Hence
(i) G1-G0 > 0 at every coverage (even the aligned cell has +221/+206);
(ii) the gain is monotone non-decreasing in c in every block;
(iii) at the phi=0.75 working point a half-deployed arrival layer plus the
gateway ordering still beats the fully deployed arrival layer alone
(shortfall 4645-4297 = 348 < gain at that inflow, ~650; expected margin
~+300; at phi=1.0 the margin is thin — report-only there);
(iv) the c=0.5 two-layer combination captures >= 0.75 of the full
two-layer repair (expected ~0.83).

GRID: scenario {heavy_beta, heavy_poisson} x phi {0.75, 1.0} x mode
{balance_dual_cover, balance4_cover} x cover {0.0, 0.5, 0.75, 1.0} x seeds
42..46 x 300 sf = 160 cells.  Every cell reports G0 (production replay)
and G1 (f-EDF replay on deep-copied arrivals) via the R189 S3 monkey-patch
of r142.e2e_replay inside run_static_e2e_cell; production code untouched.

PREREGISTERED VERDICTS (paired across seeds 42..46, t-95% CI, e2e aos_cqf):
  V1 (audit, HARD): every G0 cell bitwise == the R183 logged row
      (artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json, same scenario/phi/mode/
      cover/seed); at phi=0.75 balance4_cover cover=1.0 the G1 value is
      bitwise == the R189 S3 abp G1_e2e row (cross-probe wrapper audit).
  V2 (gateway pays at every coverage, HARD): G1-G0 paired CI excludes 0
      positively in every (mode, scenario, phi, cover) cell.
  V3 (lever scales with inflow, direction HARD on means): mean G1-G0
      non-decreasing in cover in every (mode, scenario, phi) block.
  V4 (headline substitution, HARD at phi=0.75, report-only at phi=1.0):
      [ABP(0.5)+G1] - [ABP(1.0)+G0] paired CI excludes 0 positively in
      every (mode, scenario) block — a half roll-out of the arrival layer
      plus the zero-cost gateway ordering beats the fully deployed
      arrival layer alone.
  V5 (two-layer capture floor, HARD): the per-seed median of
      [G1(0.5)-G0(0.0)] / [G1(1.0)-G0(0.0)] is >= 0.75 in every
      (mode, scenario, phi) block.
  Structural: offered totals identical across covers within a
      (scenario, phi, mode, seed) block (R183 check (iii) mirror);
      expectation-level conservation vs the same-seed R173 phi=0 anchor
      within the +-3% envelope (report).

Outputs: artifacts/legacy_5g/logs/perturb_partial_stacking_gate.json + printed table.

RUN:
  python archive/legacy_5g/tools/perturb_partial_stacking_gate.py            # full (~15 min)
  python archive/legacy_5g/tools/perturb_partial_stacking_gate.py --smoke    # 60sf sanity
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

NUM_SUBFRAMES = 300
SEEDS = (42, 43, 44, 45, 46)
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
SCENARIO_KEYS = tuple(f"{s}_{d}" for s, d in SCENARIOS)
PHIS = (0.75, 1.0)
COVERS = (0.0, 0.5, 0.75, 1.0)
MODES = ("balance_dual_cover", "balance4_cover")
MAIN = "aos_cqf"
CONSERVATION_ENVELOPE = 0.03

_TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t_crit(n: int) -> float:
    return float(_TCRIT.get(n - 1, 1.96))


def _stats(vals):
    a = np.asarray(vals, dtype=float)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "sem": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan")}
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else float("nan")
    sem = float(sd / np.sqrt(n)) if n > 1 else float("nan")
    ci = float(t_crit(n) * sem) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "std": sd, "sem": sem,
            "ci_lo": mean - ci, "ci_hi": mean + ci}


def _paired(vals_a, vals_b):
    return _stats([x - y for x, y in zip(vals_a, vals_b)])


def _ci_excludes_zero_pos(s) -> bool:
    return bool(s["ci_lo"] > 0.0)


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_e2e = _load_tool("r172_gate_r204", "perturb_static_e2e_gate.py")
_r188 = _load_tool("r188_probe_r204", "perturb_gb_edf_probe.py")


def _load_log(name: str) -> dict:
    return json.loads((ROOT / "artifacts/legacy_5g/logs" / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# R189 S3 replay patch: G0 (production) + G1 (f-EDF on deep-copied arrivals)
# ---------------------------------------------------------------------------

_G0_STASH: dict = {}
_G1_STASH: dict = {}
_orig_e2e_replay = None


def _install_replay_patch():
    global _orig_e2e_replay
    _orig_e2e_replay = _e2e.r142.e2e_replay

    def _both(params, arrivals, scheduler):
        g0 = _orig_e2e_replay(params, arrivals, scheduler)
        _G0_STASH[scheduler] = g0
        _G1_STASH[scheduler] = _r188._replay(
            params,
            [[copy.deepcopy(f) for f in batch] for batch in arrivals],
            scheduler, "G1_fedf")
        return g0

    _e2e.r142.e2e_replay = _both


def _remove_replay_patch():
    if _orig_e2e_replay is not None:
        _e2e.r142.e2e_replay = _orig_e2e_replay


def run_cell(scenario: str, distribution: str, sf: int, phi: float,
             mode: str, cover: float, seed: int) -> dict:
    t0 = time.time()
    _G0_STASH.clear()
    _G1_STASH.clear()
    _install_replay_patch()
    try:
        cell = _e2e.run_static_e2e_cell(scenario, distribution, sf, phi,
                                        mode, False, seed=seed,
                                        stagger_cover=cover)
    finally:
        _remove_replay_patch()
    g0, g1 = _G0_STASH[MAIN], _G1_STASH[MAIN]
    cell["mode"] = mode
    cell["cover"] = float(cover)
    cell["gw"] = {
        "G0_e2e": int(cell["e2e_success"][MAIN]),
        "G1_e2e": int(g1["success"]),
        "G0_stale_total": _r188._bucket_sum(g0["buckets"], "stale"),
        "G1_stale_total": _r188._bucket_sum(g1["buckets"], "stale"),
        "G1_injected": int(g1["injected"]),
        "G1_discarded": int(g1["discarded"]),
    }
    cell["wall_s"] = round(time.time() - t0, 1)
    return cell


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sf = 60 if args.smoke else args.sf
    full = (sf == NUM_SUBFRAMES)
    scenarios = [("heavy", "beta")] if args.smoke else list(SCENARIOS)
    phis = (0.75,) if args.smoke else PHIS
    covers = (0.0, 0.5, 1.0) if args.smoke else COVERS
    seeds = (42,) if args.smoke else SEEDS
    modes = ("balance_dual_cover",) if args.smoke else MODES

    # anchor logs (V1 audit)
    r183 = _load_log("perturb_balance_coverage_gate.json")
    r183_map = {(c["scenario"], float(c["phi"]), c["mode"],
                 float(c["cover"]), int(c["seed"])): c
                for c in r183["cells"]}
    r173 = _load_log("perturb_static_e2e_gate_multiseed.json")
    r173_map = {(c["scenario"], float(c["phi"]), c["col"], int(c["seed"])): c
                for c in r173["cells"]}
    r189_g1_abp = {}
    p189 = ROOT / "artifacts/legacy_5g/logs" / "perturb_fedf_extension_gate.json"
    if p189.exists():
        d189 = json.loads(p189.read_text(encoding="utf-8"))
        for c in d189.get("S3", {}).get("cells", []):
            if c.get("label") == "abp":
                r189_g1_abp[(c["scenario"], int(c["seed"]))] = \
                    c["gw"]["G1_e2e"]

    t_all = time.time()
    cells = []
    issues = []
    for scenario, distribution in scenarios:
        for mode in modes:
            for phi in phis:
                for seed in seeds:
                    block_offered = None
                    for cover in covers:
                        cell = run_cell(scenario, distribution, sf, phi,
                                        mode, cover, seed)
                        cells.append(cell)
                        print(f"    {scenario}_{distribution} {mode} "
                              f"phi={phi} c={cover} seed={seed}: "
                              f"gb={cell['gb_total_5g']} "
                              f"G0={cell['gw']['G0_e2e']} "
                              f"G1={cell['gw']['G1_e2e']} "
                              f"[{cell['wall_s']}s]", flush=True)
                        if block_offered is None:
                            block_offered = cell["audit"]["total"]
                        elif cell["audit"]["total"] != block_offered:
                            issues.append(
                                f"offered mismatch block "
                                f"{scenario}_{distribution} {mode} phi={phi} "
                                f"seed={seed}")
                        if not full:
                            continue
                        # V1: G0 bitwise == R183 row
                        ref = r183_map.get(
                            (f"{scenario}_{distribution}", float(phi), mode,
                             float(cover), int(seed)))
                        if ref is None or (
                                cell["gb_total_5g"] != ref["gb_total_5g"]
                                or cell["gw"]["G0_e2e"]
                                != ref["e2e_success"][MAIN]):
                            issues.append(
                                f"R204 V1 G0 != R183 {mode} "
                                f"{scenario}_{distribution} phi={phi} "
                                f"c={cover} seed={seed}")
                        # V1b: G1 wrapper cross-audit vs R189 S3 abp rows
                        if (mode == "balance4_cover"
                                and abs(cover - 1.0) < 1e-9
                                and abs(phi - 0.75) < 1e-9):
                            ref1 = r189_g1_abp.get(
                                (f"{scenario}_{distribution}", int(seed)))
                            if ref1 is not None \
                                    and cell["gw"]["G1_e2e"] != ref1:
                                issues.append(
                                    f"R204 V1b G1 != R189 S3 abp "
                                    f"{scenario}_{distribution} seed={seed}: "
                                    f"{cell['gw']['G1_e2e']} vs {ref1}")

    def get(mode, scen_key, phi, cover, arm):
        return [c["gw"][arm] for c in cells
                if c["scenario"] == scen_key and c["mode"] == mode
                and abs(c["phi"] - phi) < 1e-9
                and abs(c["cover"] - cover) < 1e-9]

    verdicts = {}
    if full:
        for key in SCENARIO_KEYS:
            verdicts[key] = {}
            for phi in PHIS:
                row = verdicts[key][float(phi)] = {}
                for mode in MODES:
                    gains = {c: _paired(get(mode, key, phi, c, "G1_e2e"),
                                        get(mode, key, phi, c, "G0_e2e"))
                             for c in COVERS}
                    gain_means = [gains[c]["mean"] for c in COVERS]
                    # V4: [ABP(0.5)+G1] - [ABP(1.0)+G0]
                    v4 = _paired(get(mode, key, phi, 0.5, "G1_e2e"),
                                 get(mode, key, phi, 1.0, "G0_e2e"))
                    # V5: per-seed capture of the full two-layer repair
                    caps = []
                    for g05, g00, g11 in zip(
                            get(mode, key, phi, 0.5, "G1_e2e"),
                            get(mode, key, phi, 0.0, "G0_e2e"),
                            get(mode, key, phi, 1.0, "G1_e2e")):
                        if abs(g11 - g00) > 1e-9:
                            caps.append((g05 - g00) / (g11 - g00))
                    cap_med = float(np.median(caps)) if caps else None
                    row[mode] = {
                        "g0_means": {str(c): float(np.mean(
                            get(mode, key, phi, c, "G0_e2e")))
                            for c in COVERS},
                        "g1_means": {str(c): float(np.mean(
                            get(mode, key, phi, c, "G1_e2e")))
                            for c in COVERS},
                        "V2_gain_G1_minus_G0": gains,
                        "V2_gate_pos_all_covers": bool(all(
                            _ci_excludes_zero_pos(gains[c])
                            for c in COVERS)),
                        "V3_gain_means_monotone_nondec": bool(all(
                            b >= a - 1e-9
                            for a, b in zip(gain_means, gain_means[1:]))),
                        "V4_half2layer_minus_full1layer": v4,
                        "V4_gate_pos": bool(_ci_excludes_zero_pos(v4)),
                        "V5_capture_per_seed": [round(x, 4) for x in caps],
                        "V5_capture_median": cap_med,
                        "V5_gate_ge_0p75": bool(
                            cap_med is not None and cap_med >= 0.75),
                    }

        gates = {
            "V1_identity_all_pass": not issues,
            "V2_gateway_pays_all_cells": True,
            "V3_gain_monotone_all_blocks": True,
            "V4_substitution_phi075_all_blocks": True,
            "V5_capture_floor_all_blocks": True,
        }
        for key in SCENARIO_KEYS:
            for phi in PHIS:
                for mode in MODES:
                    m = verdicts[key][float(phi)][mode]
                    gates["V2_gateway_pays_all_cells"] &= bool(
                        m["V2_gate_pos_all_covers"])
                    gates["V3_gain_monotone_all_blocks"] &= bool(
                        m["V3_gain_means_monotone_nondec"])
                    gates["V5_capture_floor_all_blocks"] &= bool(
                        m["V5_gate_ge_0p75"])
                    if abs(phi - 0.75) < 1e-9:
                        gates["V4_substitution_phi075_all_blocks"] &= bool(
                            m["V4_gate_pos"])

        # conservation vs R173 phi=0 anchors (report)
        cons = {}
        for key in SCENARIO_KEYS:
            devs = []
            for seed in SEEDS:
                anchor = r173_map.get((key, 0.0, "base_slot0", seed))
                if anchor is None:
                    continue
                blk = [c["audit"]["mean_per_sf"] for c in cells
                       if c["scenario"] == key and c["seed"] == seed
                       and abs(c["phi"] - 0.75) < 1e-9]
                if blk:
                    devs.append((float(np.mean(blk))
                                 - anchor["audit"]["mean_per_sf"])
                                / anchor["audit"]["mean_per_sf"])
            cons[key] = {
                "n_seeds": len(devs),
                "mean_dev": float(np.mean(devs)) if devs else None,
                "inside_3pct_envelope": bool(
                    devs and abs(float(np.mean(devs)))
                    <= CONSERVATION_ENVELOPE),
            }
    else:
        gates = {}
        cons = {}

    out = {
        "protocol": {
            "probe": "R204 two-layer stacking under partial ABP/DBP "
                     "deployment (coverage x f-EDF)",
            "sf": sf, "seeds": list(seeds), "phi": list(phis),
            "covers": list(covers), "modes": list(modes),
            "metric": MAIN,
            "generator": "budget_constant (R170), realloc=False, "
                         "phase_mode in balance_dual_cover/balance4_cover "
                         "(R183 EXTENDED) + G1_fedf gateway replay "
                         "(R189 S3 wrapper)",
            "pairing": "R183 coverage rows (G0 identity), R189 S3 abp rows "
                       "(G1 wrapper audit at cover=1.0 phi=0.75)",
            "smoke": bool(args.smoke),
        },
        "cells": cells,
        "verdicts": verdicts,
        "gates": gates,
        "conservation_summary": cons,
        "issues_hard": issues,
        "identity_all_pass": full and not issues,
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_partial_stacking_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nR204 wrote {out_path} ({len(cells)} cells, "
          f"wall {time.time() - t_all:.0f}s, hard issues {len(issues)})")
    if full:
        print("R204 gates:", json.dumps(gates, indent=1))
        for key in SCENARIO_KEYS:
            for phi in PHIS:
                for mode in MODES:
                    m = verdicts[key][float(phi)][mode]
                    print(f"  {key} phi={phi} {mode}: gain(c)="
                          f"{ {c: round(m['V2_gain_G1_minus_G0'][c]['mean'], 1) for c in COVERS} } "
                          f"V4={m['V4_half2layer_minus_full1layer']['mean']:.0f}"
                          f"+-{m['V4_half2layer_minus_full1layer']['sem'] * t_crit(len(SEEDS)):.0f} "
                          f"cap05={m['V5_capture_median']}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
