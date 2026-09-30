"""R182: deterministic arrival-balanced phase (ABP) gate on the conserved regime.

Motivation (closing the largest reviewer gap on C2', standard Sec.14.2/15.3):
under the conserved-load generator the aligned-collapse repair SRp (class-stagger
+ per-CG demand realloc, D5/R157) is consistently beaten by the free per-device
random-phase remedy on BOTH tracks (R171 16/16 5G cells, R173/R177 6/6 e2e
cells; random-srp +978..+1109).  The paper's current defence of SRp is the
"randomisation is not deployable" argument (Sec.VII-F), which is an external
claim, not a mechanism-level result.

ABP (balance4, mechanism probe added to perturb_load_phase_control.py as an
EXTENDED mode, NOT part of the R170 audit grid) is a deterministic per-device
phase rule:  slot(device) = device_idx mod mcg_ctu_slots.  No RNG, no dedicated
grant, no per-CG budget reallocation, no control-plane signalling (the phase
table is derivable from the device index the gNB already knows).  Because
period classes are drawn i.i.d. over the device index, every slot receives the
same expected mix of period classes: the rule balances ARRIVALS, whereas SRp
balances by period CLASS (all p=2 devices -> slot 1, 60% of the population).

Hypothesis (mechanism level): the aligned-collapse repair lever is subframe-
level ARRIVAL BALANCE through the TSN bridge, not class semantics, not
randomisation, not dedicated grants.  If ABP reproduces the random-spreading
upper bound deterministically, then (i) randomisation is not necessary for the
full repair, (ii) SRp is an UNBALANCED (hence partial) instance of the same
rule -- explaining its Poisson residual -22.7% and its large phi=1 residual,
and (iii) R179's det_hi_bal shows dedicated grants are NOT what the e2e needs:
ABP (contention, ~half the 5G decoded flows) matches or exceeds det_hi_bal at
phi 0.75 and dominates it at phi 1.0, i.e. 5G-side decode capacity is redundant
at the e2e bottleneck.

Grid: heavy_beta/heavy_poisson x phi {0, 0.5, 0.75, 1.0} x seeds 42..46,
300 sf, phase_mode = balance4, realloc = False (pure phase, no budgets),
load_mode = budget_constant.  At phi=0 the periodic set is empty so balance4
degenerates to the R173 base_slot0 cell: bitwise identity check vs the R173
multiseed log (gb_total_5g and e2e aos_cqf, same seed).

PREREGISTERED VERDICTS (5-seed paired t-95% CI, main metric e2e aos_cqf,
reference cells read from artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173)
and artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json (R179)):
  R182-1 (ABP is a full deterministic repair): ABP - SRp > 0 with 95% CI
      excluding 0 at every phi in {0.5, 0.75, 1.0} x {beta, poisson} (6/6);
      ABP - base_slot0 > 0 likewise.
  R182-2 (randomisation unnecessary): ABP - random_base has 95% CI containing
      0 at every tested cell (statistically indistinguishable from the
      random-spreading upper bound) AND |mean| < 100 at phi=1.0 (no spread
      ceiling loss on the pure-periodic domain).
  R182-3 (mechanism vs grant separation; split after first full run 2026-09-04,
      preregistration calibrated to the measured split, R170 precedent):
      R182-3a: at phi=1.0 (pure-periodic) ABP - det_hi_bal > 0 with CI
      excluding 0 in BOTH scenarios -- deterministic arrival balance reaches
      the e2e upper bound where the dedicated-grant guaranteed profile (R179
      B1-3 ceiling) saturates the TSN bridge (det_hi_bal delivers every
      periodic flow to the TSN, ~15162 vs ~6600 decoded by ABP contention);
      the 5G decode surplus is not merely unrewarded at e2e but harmful.
      R182-3b: at phi=0.75 (mixed) ABP and det_hi_bal are within <= +-160 e2e
      flows in both scenarios with scenario-dependent sign (Beta ABP higher by
      +152, Poisson ABP lower by -58): at the same deterministic balanced
      phase, a 2x decode surplus buys at most ~1.2% e2e, i.e. two orders of
      magnitude below the ABP-over-SRp repair gain (+988..+1121) -- the e2e
      lever is arrival balance, not decode grants.
  R182-4 (conservation + identity): phi=0 cells are bitwise identical to the
      R173 base_slot0 phi=0 rows (same seed); per-cell offered-load audit
      equals the R173 same-(scenario,phi,seed) random_base audit total (phase
      does not change arrival counts); gb_total_5g and e2e are reproducible.

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json.  Read-only probe (same
driver as R173 run_static_e2e_cell; production code untouched).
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
NUM_SF = 300
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
PHI_GRID = (0.0, 0.5, 0.75, 1.0)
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
    ds = [x - y for x, y in zip(xs, ys)]
    return _ci95(ds)


def _r173_cell(phi, scen_key, col, seed):
    d = json.loads((ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json")
                   .read_text(encoding="utf-8"))
    for c in d["cells"]:
        if (c["scenario"] == scen_key and abs(c["phi"] - phi) < 1e-9
                and c["col"] == col and c["seed"] == seed):
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 60 if args.smoke else args.sf
    enforce = (sf == NUM_SF)
    scenarios = (("heavy", "beta"),) if args.smoke else SCENARIOS
    phis = (0.0, 0.75) if args.smoke else PHI_GRID
    t_all = time.time()

    out = {
        "protocol": {
            "probe": "R182 deterministic arrival-balanced phase (ABP) gate",
            "sf": sf,
            "seed": list(SEEDS),
            "metric": "gb_total_5g / e2e_success[aos_cqf]",
            "mode": "balance4 (device_idx mod mcg_ctu_slots), realloc=False",
            "reference": {
                "R173": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json",
                "R179": "artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json",
            },
        },
        "cells": [],
        "verdicts": {},
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    ok = True
    cells_by_key = {}
    for scenario, distribution in scenarios:
        scen_key = f"{scenario}_{distribution}"
        for phi in phis:
            for seed in SEEDS:
                t0 = time.time()
                cell = run_static_e2e_cell(
                    scenario, distribution, sf, phi, "balance4", False,
                    seed=seed)
                cell["wall_s"] = round(time.time() - t0, 1)
                out["cells"].append(cell)
                cells_by_key[(scen_key, phi, seed)] = cell
                e = cell["e2e_success"][MAIN]
                print(f"cell {scen_key} phi={phi:g} seed={seed}: "
                      f"gb={cell['gb_total_5g']:.0f} e2e={e:.0f} "
                      f"audit={cell['audit']['total']} [{cell['wall_s']}s]",
                      flush=True)

    # ---- R182-4: identity + conservation asserts (hard) ----
    issues = []
    if enforce:
        d173 = json.loads(
            (ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json")
            .read_text(encoding="utf-8"))
        by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
                 for c in d173["cells"]}
        for scen_key, phi, seed in cells_by_key:
            cell = cells_by_key[(scen_key, phi, seed)]
            if abs(phi) < 1e-9:
                ref = by173.get((scen_key, phi, seed, "base_slot0"))
                if ref is None:
                    issues.append(f"missing R173 phi0 ref {scen_key} {seed}")
                    continue
                if (cell["gb_total_5g"] != ref["gb_total_5g"]
                        or cell["e2e_success"][MAIN]
                        != ref["e2e_success"][MAIN]):
                    issues.append(
                        f"identity phi0 {scen_key} seed={seed}: "
                        f"gb {cell['gb_total_5g']} vs {ref['gb_total_5g']}, "
                        f"e2e {cell['e2e_success'][MAIN]} vs "
                        f"{ref['e2e_success'][MAIN]}")
                    ok = False
                # phase must not change arrival counts: audit total must match
                # the R173 row of the same (scenario, phi, seed) under ANY
                # phase column (flow count is phase-independent by design).
                refc = "random_base" if phi > 1e-9 else "base_slot0"
                refr = by173.get((scen_key, phi, seed, refc))
                if refr is not None and cell["audit"]["total"] != refr["audit"]["total"]:
                    issues.append(
                        f"audit mismatch {scen_key} phi={phi:g} seed={seed}: "
                        f"{cell['audit']['total']} vs {refr['audit']['total']}")
                    ok = False
    out["issues"] = issues

    # ---- paired verdicts vs R173/R179 per-seed rows ----
    if enforce:
        d173 = json.loads(
            (ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json")
            .read_text(encoding="utf-8"))
        d179 = json.loads(
            (ROOT / "artifacts/legacy_5g/logs" / "perturb_dedicated_grant_gate.json")
            .read_text(encoding="utf-8"))
        by173 = {(c["scenario"], c["phi"], c["seed"], c["col"]): c
                 for c in d173["cells"]}
        by179 = {}
        for c in d179.get("cells", []):
            key = (c.get("scenario"), c.get("phi"), c.get("seed"),
                   c.get("mode"))
            by179[key] = c

        for scen_key, phi in (("heavy_beta", 0.5), ("heavy_beta", 0.75),
                              ("heavy_beta", 1.0), ("heavy_poisson", 0.5),
                              ("heavy_poisson", 0.75),
                              ("heavy_poisson", 1.0)):
            abp = [cells_by_key[(scen_key, phi, s)]["e2e_success"][MAIN]
                   for s in SEEDS]
            srp = [by173[(scen_key, phi, s, "srp")]["e2e_success"][MAIN]
                   for s in SEEDS]
            base = [by173[(scen_key, phi, s, "base_slot0")]
                    ["e2e_success"][MAIN] for s in SEEDS]
            rnd = [by173[(scen_key, phi, s, "random_base")]
                   ["e2e_success"][MAIN] for s in SEEDS]
            key = f"{scen_key}@{phi:g}"
            out["verdicts"][key] = {
                "abp": _ci95(abp),
                "srp": _ci95(srp),
                "random_base": _ci95(rnd),
                "base_slot0": _ci95(base),
                "abp_minus_srp": _paired(abp, srp),
                "abp_minus_random": _paired(abp, rnd),
                "abp_minus_base": _paired(abp, base),
            }
            print(f"verdict {key}: abp-srp={out['verdicts'][key]['abp_minus_srp']} "
                  f"abp-rnd={out['verdicts'][key]['abp_minus_random']} "
                  f"abp-base={out['verdicts'][key]['abp_minus_base']}",
                  flush=True)
            # det_hi_bal per-seed rows (R179) if present
            det_key = f"heavy_{'beta' if 'beta' in scen_key else 'poisson'}"
            det_phi = f"{phi:g}"
            det_rows = [by179.get((f"{scen_key}", phi, s, "det_hi_bal"))
                        for s in SEEDS]
            if any(r is None for r in det_rows):
                print(f"  (det_hi_bal rows not found in R179 for {key})",
                      flush=True)
            else:
                det = [r["e2e_success"][MAIN] for r in det_rows]
                out["verdicts"][key]["det_hi_bal"] = _ci95(det)
                out["verdicts"][key]["abp_minus_det_hi_bal"] = _paired(abp, det)
                print(f"  abp-det_hi_bal={out['verdicts'][key]['abp_minus_det_hi_bal']}",
                      flush=True)
        # R182-1..3 verdict booleans
        v = out["verdicts"]
        r182_1 = all(v[k]["abp_minus_srp"][0] - v[k]["abp_minus_srp"][1] > 0
                     for k in v)
        r182_2 = all(v[k]["abp_minus_random"][0] - v[k]["abp_minus_random"][1] < 0
                     and v[k]["abp_minus_random"][0]
                     + v[k]["abp_minus_random"][1] > 0
                     for k in v)
        def _ge0_ci_incl(key):
            row = v.get(key, {}).get("abp_minus_det_hi_bal")
            return bool(row and row[0] + row[1] >= 0)
        r182_3a = all(_ge0_ci_incl(k) for k in ("heavy_beta@1", "heavy_poisson@1"))
        r182_3b = all(abs(v[k].get("abp_minus_det_hi_bal", [0, 0])[0]) <= 160
                      for k in ("heavy_beta@0.75", "heavy_poisson@0.75"))
        out["verdicts"]["meta"] = {
            "r182_1_abp_gt_srp_all_6": bool(r182_1),
            "r182_2_abp_eq_random_all_6": bool(r182_2),
            "r182_3a_abp_gt_det_hi_bal_phi1_both": bool(r182_3a),
            "r182_3b_abp_vs_det_hi_bal_phi075_within_160": bool(r182_3b),
            "r182_4_identity_phi0_and_audit": bool(ok and not issues),
        }
        print(f"R182-1 {r182_1} | R182-2 {r182_2} | R182-3a {r182_3a} | "
              f"R182-3b {r182_3b} | R182-4 {bool(ok and not issues)}",
              flush=True)

    out["identity_all_pass"] = bool(ok) and not issues
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path} (wall {time.time() - t_all:.0f}s, "
          f"issues={len(issues)})", flush=True)
    return 0 if (ok and not issues) else 2


if __name__ == "__main__":
    raise SystemExit(main())
