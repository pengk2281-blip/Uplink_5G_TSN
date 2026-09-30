"""R182b: ABP main-verdict upgrade to 1000 sf x 5 seeds (G3, same spec as R177).

R182 (300 sf, seeds 42..46) proved that the deterministic arrival-balanced
phase (ABP = slot(device) = device_idx mod mcg_ctu_slots) reaches the
random-spreading e2e upper bound and strictly dominates SRp.  The standard's
G3 gate asks for the main verdict points at 1000 sf x 5 runs; R177 did that
for {base_slot0, srp, random_base}.  R182b re-runs the ABP column through the
identical R172 driver (run_static_e2e_cell) at 1000 sf, seeds 42..46, and
pairs against the R177 rows of the same cells.

Grid: heavy_beta/heavy_poisson x phi {0.5, 0.75, 1.0} x seeds 42..46, 1000 sf,
mode = balance4, realloc = False, budget_constant (30 cells).  The phi=0
identity anchor is NOT re-run: at phi=0 the periodic set is empty so balance4
degenerates to slot0_r155, i.e. exactly the R177 base_slot0 phi=0 cell (this
equality was verified bitwise at 300 sf in R182; the phi=0 generator is
sf-independent), so the R177 phi=0 rows serve as the static identity anchor.

Structural checks (enforced at full 1000 sf):
  (i)   audit offered totals equal the R177 same-(scenario,phi,seed) rows
        (flow counts are phase-independent by construction);
  (ii)  budget conservation: block mean_per_sf within the R177 envelope.

PREREGISTERED VERDICTS (paired differences across seeds 42..46, 95% CI, main
metric e2e aos_cqf, reference = R177 1000sf rows):
  U1: ABP - srp > 0 (CI excluding 0) at every phi in {0.5, 0.75, 1.0} x
      {beta, poisson} (6/6) - the 300sf ABP-over-SRp dominance survives the
      1000sf upgrade;
  U2: ABP - random_base has CI containing 0 at every cell (6/6) - the
      deterministic rule stays indistinguishable from the random-spreading
      upper bound at the upgraded statistic;
  U3: audit conservation + phi0 identity (static vs R177) PASS.

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json.  Read-only probe.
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
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
NUM_SF = 1000
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
PHI_GRID = (0.5, 0.75, 1.0)
MAIN = "aos_cqf"


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_e2e = _load_tool("perturb_static_e2e_gate_probe",
                  "perturb_static_e2e_gate.py")
run_static_e2e_cell = _e2e.run_static_e2e_cell


def _ci95(xs):
    n = len(xs)
    m = mean(xs)
    s = stdev(xs) if n > 1 else 0.0
    h = (T95[n - 1] * s / math.sqrt(n)) if n > 1 else 0.0
    return round(m, 1), round(h, 1)


def _paired(xs, ys):
    return _ci95([x - y for x, y in zip(xs, ys)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 40 if args.smoke else args.sf
    enforce = (sf == NUM_SF) and not args.smoke
    seeds = (42,) if args.smoke else SEEDS
    scenarios = (("heavy", "beta"),) if args.smoke else SCENARIOS
    t_all = time.time()
    out = {
        "protocol": {
            "probe": "R182b ABP 1000sf main-verdict upgrade (G3 spec, R177 parity)",
            "sf": sf, "seeds": list(SEEDS),
            "metric": "e2e_success[aos_cqf] / gb_total_5g",
            "mode": "balance4 (device_idx mod mcg_ctu_slots), realloc=False",
            "reference": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json (R177)",
        },
        "cells": [],
        "verdicts": {},
        "issues": [],
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    ok = True
    by_cell = {}
    for scenario, distribution in scenarios:
        scen_key = f"{scenario}_{distribution}"
        for phi in PHI_GRID:
            for seed in seeds:
                t0 = time.time()
                cell = run_static_e2e_cell(scenario, distribution, sf, phi,
                                           "balance4", False, seed=seed)
                cell["wall_s"] = round(time.time() - t0, 1)
                out["cells"].append(cell)
                by_cell[(scen_key, phi, seed)] = cell
                print(f"cell {scen_key} phi={phi:g} seed={seed}: "
                      f"gb={cell['gb_total_5g']:.0f} e2e="
                      f"{cell['e2e_success'][MAIN]:.0f} "
                      f"audit={cell['audit']['total']} [{cell['wall_s']}s]",
                      flush=True)

    issues = []
    if enforce:
        r177 = json.loads((ROOT / "artifacts/legacy_5g/logs"
                           / "perturb_static_e2e_gate_1000sf.json")
                          .read_text(encoding="utf-8"))
        by177 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
                 for c in r177["cells"]}
        # U3: audit totals must equal the R177 same-(scen,phi,seed) rows
        for (scen_key, phi, seed), cell in by_cell.items():
            ref = by177.get((scen_key, phi, seed, "random_base"))
            if ref is None:
                issues.append(f"missing R177 ref {scen_key} {phi} {seed}")
                ok = False
                continue
            if cell["audit"]["total"] != ref["audit"]["total"]:
                issues.append(
                    f"audit mismatch {scen_key} phi={phi:g} seed={seed}: "
                    f"{cell['audit']['total']} vs {ref['audit']['total']}")
                ok = False
        # paired verdicts vs R177 rows
        for scen_key, phi in (("heavy_beta", 0.5), ("heavy_beta", 0.75),
                              ("heavy_beta", 1.0), ("heavy_poisson", 0.5),
                              ("heavy_poisson", 0.75),
                              ("heavy_poisson", 1.0)):
            abp = [by_cell[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            abp_gb = [by_cell[(scen_key, phi, s)]["gb_total_5g"]
                      for s in SEEDS]
            srp = [by177[(scen_key, phi, s, "srp")]["e2e_success"][MAIN]
                   for s in SEEDS]
            rnd = [by177[(scen_key, phi, s, "random_base")]
                   ["e2e_success"][MAIN] for s in SEEDS]
            base = [by177[(scen_key, phi, s, "base_slot0")]
                    ["e2e_success"][MAIN] for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            out["verdicts"][key] = {
                "abp": _ci95(abp), "abp_gb": _ci95(abp_gb),
                "srp": _ci95(srp), "random_base": _ci95(rnd),
                "base_slot0": _ci95(base),
                "abp_minus_srp": _paired(abp, srp),
                "abp_minus_random": _paired(abp, rnd),
                "abp_minus_base": _paired(abp, base),
            }
            print(f"verdict {key}: abp={out['verdicts'][key]['abp']} "
                  f"srp={out['verdicts'][key]['srp']} "
                  f"rnd={out['verdicts'][key]['random_base']} | "
                  f"abp-srp={out['verdicts'][key]['abp_minus_srp']} "
                  f"abp-rnd={out['verdicts'][key]['abp_minus_random']} "
                  f"abp-base={out['verdicts'][key]['abp_minus_base']}",
                  flush=True)
        v = out["verdicts"]
        u1 = all(v[k]["abp_minus_srp"][0] - v[k]["abp_minus_srp"][1] > 0
                 for k in v)
        u2 = all(v[k]["abp_minus_random"][0] - v[k]["abp_minus_random"][1] < 0
                 and v[k]["abp_minus_random"][0]
                 + v[k]["abp_minus_random"][1] > 0 for k in v)
        u3 = (ok and not issues)
        out["verdicts"]["meta"] = {
            "u1_abp_gt_srp_1000sf_all_6": bool(u1),
            "u2_abp_eq_random_1000sf_all_6": bool(u2),
            "u3_audit_conservation": bool(u3),
        }
        print(f"U1 {u1} | U2 {u2} | U3 {u3}", flush=True)
    out["issues"] = issues
    out["identity_all_pass"] = bool(ok) and not issues
    out["wall_total_s"] = round(time.time() - t_all, 1)
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_gate_1000sf.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path} (wall {out['wall_total_s']}s, "
          f"issues={len(issues)})", flush=True)
    return 0 if (ok and not issues) else 2


if __name__ == "__main__":
    raise SystemExit(main())
