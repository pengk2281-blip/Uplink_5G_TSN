# -*- coding: utf-8 -*-
"""R183: execution-coverage robustness of the arrival-balanced mechanisms.

Context (C2'/C5' mechanism story, template B): R181 measured execution
fidelity for the class-stagger SRp (only the stagger offsets are partially
applied; per-CG budgets stay at the full SRp configuration).  R182/R182c/
R182e upgraded the mechanism itself to the arrival-balanced family (ABP,
balance_class, balance_dual/DBP), but those gates assume perfect execution:
every periodic device implements its balanced phase.  A deployment reviewer
will ask: what if the balanced phase table is only partially rolled out --
mis-classification, RRC reconfiguration latency or device churn leaves a
fraction of periodic devices on the aligned slot 0?  R183 measures the same
execution-fidelity axis for the balanced mechanisms.

Coverage semantics: realloc=False (the balanced mechanisms need no per-CG
budget reallocation -- the R182/R182c/R182e convention).  A periodic device
executes its balanced phase only when its dedicated coverage draw u_i < c
(the same nested monotone draw machinery as R181, same seed -> same u_i);
otherwise it stays on the aligned slot 0.  c=1.0 degenerates exactly to the
full mode (identity vs the R182e/R182 logs); c=0.0 degenerates to the
aligned base (identity vs R173 base_slot0).

Grid: heavy_beta/heavy_poisson x phi {0.75, 1.0} x mode {balance_dual_cover,
balance4_cover} x cover {0.0, 0.25, 0.5, 0.75, 0.9, 1.0} x seeds 42..46 x
300 sf = 240 cells.  Metric = e2e aos_cqf (same pipeline as R172-R182).

PREREGISTERED VERDICTS (paired across seeds 42..46, t-95% CI, 300 sf):
  V1 execution headroom: e2e(cover=0.9) within noise of e2e(cover=1.0)
     (paired CI includes 0) in every (mode, scenario, phi) block -- a 10%
     execution mis-placement is cheap for the balanced mechanisms, as it was
     for SRp (R181 V1).
  V2 repair significance: e2e(cover=1.0) - e2e(cover=0.0) paired CI excludes
     0 in every block -- the balanced mechanism repairs at full execution in
     the aligned domain (and the means are monotone in cover; monotonicity is
     reported, not gated).
  V3 graceful degradation: median per-seed capture fraction of the full
     repair already reached at cover=0.5 is >= 0.6 in every balance_dual_cover
     block -- sub-linear robust repair (mirror of R181 V2).
  V4 mechanism choice dominates execution fidelity (headline, DBP vs the R181
     SRp-stagger rows, same scenario/phi/cover/seed; SRp keeps its R181
     realloc=True semantics -- its definitional budget machinery):
     V4a  paired DBP(c) - SRp(c) CI excludes 0 at c in {0.25, 0.5, 0.75} in
          every block -- the balanced mechanism is still strictly better than
          class-stagger at quarter/half/three-quarter adoption.
     V4b  coverage floor: the smallest c* in {0.25, 0.5, 0.75, 0.9, 1.0} with
          paired DBP(c*) - SRp(1.0) CI excluding 0 in every block.  The gate
          is c* <= 0.5: DBP needs at most half adoption to beat the FULLY
          deployed class-stagger incumbent.
  V5 family equivalence under coverage (report-only): ABP(c) - DBP(c) paired
     CI includes 0 in all blocks -- random coverage randomness dominates the
     member micro-structure, so execution-layer robustness is family-wide.

Structural checks (full 300 sf):
  (i)   cover=1.0 cell == full-mode log row bitwise (gb_total_5g AND e2e
        aos_cqf): balance_dual_cover == R182e balance_dual; balance4_cover
        == R182 balance4 (same scenario/phi/seed);
  (ii)  cover=0.0 cell == R173 base_slot0 row bitwise (aligned base);
  (iii) offered totals identical across the six cover columns of a
        (scenario, phi, seed) block;
  (iv)  expectation-level conservation vs the same-seed R173 phi=0 anchor
        within the +-3% envelope (mirror R181).

Evidence: artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json.  Read-only probe; no
production code is touched (EXTENDED phase modes + additive coverage draws).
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
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r183"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r172 = _load_tool("perturb_static_e2e_gate_probe", "perturb_static_e2e_gate.py")

NUM_SUBFRAMES = 300
SEEDS = (42, 43, 44, 45, 46)
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
SCENARIO_KEYS = tuple(f"{s}_{d}" for s, d in SCENARIOS)
PHIS = (0.75, 1.0)
COVERS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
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


def _load_log(name: str) -> dict:
    return json.loads((ROOT / "artifacts/legacy_5g/logs" / name).read_text(encoding="utf-8"))


def _ci_has_zero(s) -> bool:
    return bool(s["ci_lo"] <= 0 <= s["ci_hi"])


def _ci_excludes_zero(s) -> bool:
    return bool(0.0 < s["ci_lo"] or s["ci_hi"] < 0.0)


def run_cell(scenario: str, distribution: str, sf: int, phi: float,
             mode: str, cover: float, seed: int) -> dict:
    t0 = time.time()
    cell = r172.run_static_e2e_cell(
        scenario, distribution, sf, phi, mode, False,
        seed=seed, stagger_cover=cover)
    cell["mode"] = mode
    cell["cover"] = float(cover)
    cell["wall_s"] = round(time.time() - t0, 1)
    return cell


def _slot_stats(cell: dict) -> dict:
    by_slot = cell.get("audit", {}).get("by_slot", {})
    ints = sorted(int(k) for k in by_slot if int(k) < 64)
    vals = [int(by_slot[str(s)]) for s in ints]
    total = int(cell["audit"]["total"])
    s0 = int(by_slot.get("0", 0))
    maxdev = 0
    if vals:
        m = float(np.mean(vals))
        maxdev = max(abs(v - m) for v in vals)
    return {
        "total": total,
        "slot0": s0,
        "slot0_share": round(s0 / total, 4) if total else None,
        "slot_maxdev_vs_mean": round(float(maxdev), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sf = 40 if args.smoke else args.sf
    full = (sf == NUM_SUBFRAMES)
    scenarios = [("heavy", "beta")] if args.smoke else list(SCENARIOS)
    phis = (0.75,) if args.smoke else PHIS
    covers = (0.0, 0.5, 1.0) if args.smoke else COVERS
    seeds = (42,) if args.smoke else SEEDS
    modes = MODES if full else ("balance_dual_cover",)

    # anchor logs (identity + pairing references)
    r182 = _load_log("perturb_arrival_balance_gate.json")
    r182e = _load_log("perturb_arrival_balance_dual_gate.json")
    r173 = _load_log("perturb_static_e2e_gate_multiseed.json")
    r181 = _load_log("perturb_stagger_coverage_gate.json")

    def by_key(cells, keyfn):
        out = {}
        for c in cells:
            out[keyfn(c)] = c
        return out

    full_mode = {}
    for c in r182e["cells"]:
        if c["phase_mode"] == "balance_dual" and c.get("order") == "random":
            full_mode[("balance_dual", c["scenario"], float(c["phi"]),
                       int(c["seed"]))] = c
    for c in r182["cells"]:
        if c["phase_mode"] == "balance4":
            full_mode[("balance4", c["scenario"], float(c["phi"]),
                       int(c["seed"]))] = c
    r173_map = by_key(r173["cells"],
                      lambda c: (c["scenario"], float(c["phi"]),
                                 c["col"], int(c["seed"])))
    r181_map = by_key(r181["cells"],
                      lambda c: (c["scenario"], float(c["phi"]),
                                 float(c["cover"]), int(c["seed"])))

    def srp_row(key, phi, cover, seed):
        return r181_map.get((key, float(phi), float(cover), int(seed)))

    t_all = time.time()
    cells = []
    issues = []
    for scenario, distribution in scenarios:
        for mode in modes:
            for phi in phis:
                for seed in seeds:
                    block_offered = None
                    for cover in covers:
                        cell = run_cell(scenario, distribution, sf, phi, mode,
                                        cover, seed)
                        cells.append(cell)
                        if block_offered is None:
                            block_offered = cell["audit"]["total"]
                        elif cell["audit"]["total"] != block_offered:
                            issues.append(
                                f"offered mismatch block {scenario}_{distribution}"
                                f" {mode} phi={phi} seed={seed}")
                        key = f"{scenario}_{distribution}"
                        if not full:
                            continue
                        if abs(cover - 1.0) < 1e-9:
                            full_name = ("balance_dual" if mode
                                         == "balance_dual_cover"
                                         else "balance4")
                            anchor = full_mode.get(
                                (full_name, key, float(phi), int(seed)))
                            if anchor is not None and (
                                    cell["gb_total_5g"] != anchor["gb_total_5g"]
                                    or cell["e2e_success"][MAIN]
                                    != anchor["e2e_success"][MAIN]):
                                issues.append(
                                    f"R183 {mode} cover=1.0 != {full_name} "
                                    f"{key} phi={phi} seed={seed}: gb "
                                    f"{cell['gb_total_5g']} vs "
                                    f"{anchor['gb_total_5g']}, e2e "
                                    f"{cell['e2e_success'][MAIN]} vs "
                                    f"{anchor['e2e_success'][MAIN]}")
                        if abs(cover) < 1e-9:
                            base = r173_map.get(
                                (key, float(phi), "base_slot0", int(seed)))
                            if base is not None and (
                                    cell["gb_total_5g"] != base["gb_total_5g"]
                                    or cell["e2e_success"][MAIN]
                                    != base["e2e_success"][MAIN]):
                                issues.append(
                                    f"R183 {mode} cover=0.0 != R173 base "
                                    f"{key} phi={phi} seed={seed}: gb "
                                    f"{cell['gb_total_5g']} vs "
                                    f"{base['gb_total_5g']}, e2e "
                                    f"{cell['e2e_success'][MAIN]} vs "
                                    f"{base['e2e_success'][MAIN]}")

    # paired stats per (mode, scenario, phi, cover)
    stats = {}
    for key in SCENARIO_KEYS:
        for mode in MODES:
            stats.setdefault(key, {})[mode] = {}
            for phi in PHIS:
                row = stats[key][mode][float(phi)] = {}
                for cover in COVERS:
                    vals = [c["e2e_success"][MAIN] for c in cells
                            if c["scenario"] == key and c["mode"] == mode
                            and abs(c["phi"] - phi) < 1e-9
                            and abs(c["cover"] - cover) < 1e-9]
                    slot_rows = [_slot_stats(c) for c in cells
                                 if c["scenario"] == key and c["mode"] == mode
                                 and abs(c["phi"] - phi) < 1e-9
                                 and abs(c["cover"] - cover) < 1e-9]
                    row[float(cover)] = {
                        "e2e_aos": _stats(vals),
                        "gb_5g": _stats([c["gb_total_5g"] for c in cells
                                         if c["scenario"] == key
                                         and c["mode"] == mode
                                         and abs(c["phi"] - phi) < 1e-9
                                         and abs(c["cover"] - cover) < 1e-9]),
                        "slot0_share_mean": round(float(np.mean(
                            [r["slot0_share"] for r in slot_rows])), 4),
                    }

    verdicts = {}
    if full:
        for key in SCENARIO_KEYS:
            verdicts[key] = {}
            for phi in PHIS:
                def get(mode, cov):
                    return [c["e2e_success"][MAIN] for c in cells
                            if c["scenario"] == key and c["mode"] == mode
                            and abs(c["phi"] - phi) < 1e-9
                            and abs(c["cover"] - cov) < 1e-9]

                row = verdicts[key][float(phi)] = {}
                for mode in MODES:
                    e0, e09, e1 = get(mode, 0.0), get(mode, 0.9), get(mode, 1.0)
                    v1 = _paired(e09, e1)
                    span = _paired(e1, e0)
                    caps = {}
                    for cov in (0.25, 0.5, 0.75):
                        per = []
                        for a, b, c0 in zip(get(mode, cov), e0, e1):
                            if abs(c0 - b) > 1e-9:
                                per.append((a - b) / (c0 - b))
                        caps[cov] = float(np.nanmedian(per)) if per else None
                    v3 = (mode == "balance_dual_cover"
                          and caps[0.5] is not None
                          and caps[0.5] >= 0.6)
                    means = [float(np.mean(get(mode, c))) for c in COVERS]
                    row[mode] = {
                        "V1_headroom_09_vs_10": v1,
                        "V1_gate_ci_has_zero": bool(_ci_has_zero(v1)),
                        "V2_span_10_minus_00": span,
                        "V2_gate_excludes_zero": bool(_ci_excludes_zero(span)),
                        "V2_mean_monotone_in_cover": bool(
                            all(b >= a for a, b in zip(means, means[1:]))),
                        "V3_capture_median_05": caps[0.5],
                        "V3_gate_capture_ge_0p6": bool(v3),
                        "capture_median_025": caps[0.25],
                        "capture_median_075": caps[0.75],
                    }
                # headline: DBP vs the R181 SRp-stagger rows
                d0 = get("balance_dual_cover", 0.0)
                d1 = get("balance_dual_cover", 1.0)
                srp0 = [srp_row(key, phi, 0.0, s)["e2e_success"][MAIN]
                        for s in SEEDS]
                srp1 = [srp_row(key, phi, 1.0, s)["e2e_success"][MAIN]
                        for s in SEEDS]
                v4a = {str(c): _paired(get("balance_dual_cover", c),
                                       [srp_row(key, phi, c, s)[
                                           "e2e_success"][MAIN]
                                        for s in SEEDS])
                       for c in (0.25, 0.5, 0.75)}
                floor = None
                for c in (0.25, 0.5, 0.75, 0.9, 1.0):
                    p = _paired(get("balance_dual_cover", c), srp1)
                    if _ci_excludes_zero(p):
                        floor = c
                        break
                v5 = []
                for c in COVERS:
                    p = _paired(get("balance4_cover", c),
                                get("balance_dual_cover", c))
                    v5.append({"cover": c, "ABP_minus_DBP": p,
                               "ci_has_zero": bool(_ci_has_zero(p))})
                row["DBP_vs_SRp_partial_execution"] = {
                    "V4a_025_050_075_ci_excl_0": {
                        str(c): bool(_ci_excludes_zero(v4a[str(c)]))
                        for c in (0.25, 0.5, 0.75)},
                    "V4a_paired": v4a,
                    "V4b_coverage_floor_c_star": floor,
                    "V4b_gate_c_star_le_0p5": bool(
                        floor is not None and floor <= 0.5),
                    "DBP_span_10_minus_00": _paired(d1, d0),
                    "SRp_span_10_minus_00": _paired(srp1, srp0),
                    "V5_ABP_eq_DBP_under_cover": v5,
                }

    # expectation-level conservation vs same-seed R173 phi=0 anchors
    cons = {}
    if full:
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
                "per_seed_dev": [round(x, 5) for x in devs],
                "inside_3pct_envelope": bool(
                    devs and abs(float(np.mean(devs)))
                    <= CONSERVATION_ENVELOPE),
            }

    # family-wide gate summary
    gates = {
        "V1_headroom_all_blocks": True,
        "V2_repair_significant_all_blocks": True,
        "V3_capture_ge_0p6_all_dbp_blocks": True,
        "V4a_dbp_gt_srp_partial_all_blocks": True,
        "V4b_c_star_le_0p5": True,
    }
    if full:
        for key in SCENARIO_KEYS:
            for phi in PHIS:
                row = verdicts[key][float(phi)]
                for mode in MODES:
                    m = row[mode]
                    gates["V1_headroom_all_blocks"] &= bool(
                        m["V1_gate_ci_has_zero"])
                    gates["V2_repair_significant_all_blocks"] &= bool(
                        m["V2_gate_excludes_zero"])
                    if mode == "balance_dual_cover":
                        gates["V3_capture_ge_0p6_all_dbp_blocks"] &= bool(
                            m["V3_gate_capture_ge_0p6"])
                v4 = row["DBP_vs_SRp_partial_execution"]
                gates["V4a_dbp_gt_srp_partial_all_blocks"] &= all(
                    v4["V4a_025_050_075_ci_excl_0"].values())
                gates["V4b_c_star_le_0p5"] &= bool(
                    v4["V4b_gate_c_star_le_0p5"])

    out = {
        "protocol": {
            "probe": "R183 execution-coverage robustness of ABP/DBP",
            "sf": sf, "seeds": list(seeds), "phi": list(phis),
            "covers": list(covers), "modes": list(modes),
            "metric": MAIN,
            "generator": "budget_constant (R170), realloc=False, "
                         "phase_mode in balance_dual_cover/balance4_cover "
                         "(R183 EXTENDED)",
            "pairing": "R181 stagger_cover rows (realloc=True, SRp "
                       "definitional budgets) for SRp references; "
                       "R173 base_slot0 for cover=0; R182e/R182 for cover=1",
            "smoke": bool(args.smoke),
        },
        "cells": cells,
        "stats": stats,
        "verdicts": verdicts,
        "conservation_summary": cons,
        "gates": gates,
        "issues_hard": issues,
        "identity_all_pass": full and not issues,
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_balance_coverage_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nR183 wrote {out_path} ({len(cells)} cells, "
          f"wall {time.time() - t_all:.0f}s, hard issues {len(issues)})")
    if full:
        print("R183 gates:", gates)
        for key in SCENARIO_KEYS:
            for phi in PHIS:
                v4 = verdicts[key][float(phi)]["DBP_vs_SRp_partial_execution"]
                print(f"  {key} phi={phi}: c*={v4['V4b_coverage_floor_c_star']} "
                      f"V4a={v4['V4a_025_050_075_ci_excl_0']} "
                      f"V5 zero-count={sum(1 for v in v4['V5_ABP_eq_DBP_under_cover'] if not v['ci_has_zero'])}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
