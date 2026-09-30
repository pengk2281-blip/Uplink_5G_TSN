"""R191 (2026-09-04): f-EDF stacking evidence upgrade — 1000 sf x phi-grid
full factorial + light 1000 sf no-harm + theorem/certificate extension
(eval-only, pre-registered).

MOTIVATION (registered gap, R190 adjudication P1): the "composes" verdict
(R189 S3) rests on 300 sf x phi=0.75 single working point; the project's own
G3 standard (main-verdict points at 1000 sf) and the reviewer question "does
the stacking hold at other phi and at manuscript timescale" require the full
grid.  R190's theorem verification is likewise extended to the 1000 sf grid.

STAGE A (static conserved track, 1000 sf):
    {heavy_beta, heavy_poisson} x phi {0.5, 0.75, 1.0} x phase {slot0_r155
    (aligned), random_per_device (random), balance4 (abp)} x seeds 42..46
    = 90 cells.  Per cell: G0 (production hash) / G1 (f-EDF) e2e aos_cqf via
    the wrapped-replay pattern (R189 S3), gb5g, gb-stage stale, offline
    bipartite-matching optimum, theorem-model EDF, capacity certificate,
    production shortfall vs cap discards (R190 machinery).

STAGE B (light agent track, 1000 sf): {beta_light, poisson_light} x seeds
    42..46, A0 arm, G0 vs G1 (R189 run_agent_cell at 1000 sf).

PREREGISTERED VERDICTS (5-seed paired t-95% CI, t_crit=2.776):
  V1 (composes at manuscript scale, HARD): on balance4, G1 - G0 > 0 with CI
      excluding 0 at phi {0.75, 1.0} in BOTH scenarios (4/4) — the
      overload/collapse domain where the mechanism predicts ordering deaths.
  V2 (no-harm, HARD): G1 - G0 CI lower bound >= 0 in all 18 static cells.
  V3 (phi=0.5 descriptive): gain on balance4 at phi=0.5 reported; CI
      containing 0 is interpreted as "bridge near capacity at lower periodic
      share — no ordering deaths to recover", consistent with the
      certificate-scaling prediction, NOT a failure.
  V4 (inflow scaling, descriptive): mean gain(abp) > mean gain(aligned) in
      all 6 scenario x phi cells (ordering lever scales with gateway inflow).
  V5 (theorem extension, HARD): theorem-model EDF == offline optimum
      bitwise in all 90 cells; production G1 shortfall <= cap discards
      (ideally = 0) in all cells.
  V6 (certificate scaling, descriptive): certified capacity loss on balance4
      non-decreasing in phi per scenario (2/2) — the R190 Corollary-1
      prediction on the phi axis.
  V7 (audit, HARD): G0 e2e AND gb5g bitwise == the registered 1000 sf
      anchors — base_slot0 / random_base vs R177
      (artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json), balance4 vs R182b
      (artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json), same seed/phi.
  V8 (light 1000 sf no-harm, HARD): G1 - G0 CI lower bound >= 0 in both
      light scenarios.

RUN:
  python extensions/legacy_5g/tools/r191_fedf_stacking_fullgrid.py            # full (~45 min)
  python extensions/legacy_5g/tools/r191_fedf_stacking_fullgrid.py --smoke    # seed 42, phi 0.75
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
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SEEDS = (42, 43, 44, 45, 46)
SF_FULL = 1000
PHI_GRID = (0.5, 0.75, 1.0)
PHASES = (("slot0_r155", "aligned", "base_slot0"),
          ("random_per_device", "random", "random_base"),
          ("balance4", "abp", None))
T_CRIT = 2.7764451051977934


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r188 = _load_tool("r188_probe", "perturb_gb_edf_probe.py")
_e2e = _load_tool("e2e_gate", "perturb_static_e2e_gate.py")
_r190 = _load_tool("r190_verify", "r190_fedf_optimality_verify.py")
_r189 = _load_tool("r189_gate", "perturb_fedf_extension_gate.py")


def paired_ci(diffs) -> dict:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = T_CRIT * se
    return {"mean": mean, "ci_lo": mean - half, "ci_hi": mean + half,
            "n": n}


# ---------------------------------------------------------------------------
# Stage A: static full grid
# ---------------------------------------------------------------------------

def run_static_cell_full(scenario: str, distribution: str, phi: float,
                         phase_mode: str, label: str, seed: int,
                         sf: int) -> dict:
    stash = {"G0": {}, "G1": {}}
    _orig = _e2e.r142.e2e_replay

    def _wrap(params, arrivals, scheduler):
        if "arrivals" not in stash:
            stash["arrivals"] = [[copy.deepcopy(f) for f in b]
                                 for b in arrivals]
        g0 = _orig(params, arrivals, scheduler)
        g1 = _r188._replay(params,
                           [[copy.deepcopy(f) for f in b]
                            for b in stash["arrivals"]],
                           scheduler, "G1_fedf")
        stash["G0"][scheduler] = g0
        stash["G1"][scheduler] = g1
        return g0

    _e2e.r142.e2e_replay = _wrap
    try:
        cell = _e2e.run_static_e2e_cell(scenario, distribution, sf, phi,
                                        phase_mode, False, seed=seed)
    finally:
        _e2e.r142.e2e_replay = _orig

    params = _r190._params_of(cell)
    flows = [f for b in stash["arrivals"] for f in b]
    cap = params.tsn_queue_size
    opt = _r190.offline_optimum(flows, params, cap)
    edf_t = _r190.theorem_edf(flows, params, cap)
    g0, g1 = stash["G0"]["aos_cqf"], stash["G1"]["aos_cqf"]
    return {
        "scenario": cell["scenario"],
        "phi": float(phi),
        "label": label,
        "seed": seed,
        "gb5g": int(cell["gb_total_5g"]),
        "arrived": int(cell["n_arrivals_tsn"]),
        "G0_e2e": int(g0["success"]),
        "G1_e2e": int(g1["success"]),
        "G0_stale_gb": _r188._bucket_sum(g0["buckets"], "stale", "gb"),
        "G1_stale_gb": _r188._bucket_sum(g1["buckets"], "stale", "gb"),
        "G1_cap_discard": _r188._bucket_sum(g1["buckets"], "cap"),
        "offline_optimum": opt,
        "theorem_edf": edf_t,
        "gap_theorem": opt - edf_t,
        "prod_shortfall": opt - int(g1["success"]),
        "certified_capacity_loss": len(flows) - opt,
        "wall_s": cell["wall_s"],
    }


def _anchor_maps():
    r177 = {}
    d = json.loads((ROOT / "artifacts/legacy_5g/logs" /
                    "perturb_static_e2e_gate_1000sf.json").read_text(
                        encoding="utf-8"))
    for c in d.get("cells", []):
        r177[(c["scenario"], float(c["phi"]), int(c["seed"]),
              c["col"])] = c
    r182b = {}
    d = json.loads((ROOT / "artifacts/legacy_5g/logs" /
                    "perturb_arrival_balance_gate_1000sf.json").read_text(
                        encoding="utf-8"))
    for c in d.get("cells", []):
        if c.get("phase_mode") == "balance4":
            r182b[(c["scenario"], float(c["phi"]), int(c["seed"]))] = c
    return r177, r182b


def stage_a(seeds, sf, phis, enforce):
    cells = []
    by_key = {}
    t0 = time.time()
    for scenario, distribution in (("heavy", "beta"), ("heavy", "poisson")):
        for phi in phis:
            for phase_mode, label, _col in PHASES:
                for seed in seeds:
                    row = run_static_cell_full(scenario, distribution, phi,
                                               phase_mode, label, seed, sf)
                    cells.append(row)
                    by_key[(row["scenario"], phi, label, seed)] = row
                    print(f"  {row['scenario']} phi={phi:g} {label} s{seed}:"
                          f" gb={row['gb5g']} G0={row['G0_e2e']}"
                          f" G1={row['G1_e2e']} opt={row['offline_optimum']}"
                          f" gap={row['gap_theorem']}"
                          f" short={row['prod_shortfall']}"
                          f" cert={row['certified_capacity_loss']}"
                          f" [{row['wall_s']}s]", flush=True)
    out = {"sf": sf, "seeds": list(seeds), "cells": cells}
    if not enforce:
        return out

    # ---- verdicts ----
    v = {}
    diffs = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        for phi in phis:
            for label in ("aligned", "random", "abp"):
                d = [by_key[(scen, phi, label, s)]["G1_e2e"]
                     - by_key[(scen, phi, label, s)]["G0_e2e"]
                     for s in seeds]
                diffs[(scen, phi, label)] = d
                v[f"{scen}@{phi:g}@{label}"] = paired_ci(d)
    v1_cells = [f"{scen}@{phi:g}@abp" for scen in
                ("heavy_beta", "heavy_poisson") for phi in (0.75, 1.0)]
    v["V1_composes_overload_domain"] = {
        "cells": v1_cells,
        "values": {k: v[k] for k in v1_cells},
        "PASS": all(v[k]["ci_lo"] > 0 for k in v1_cells),
    }
    v2_cells = [f"{scen}@{phi:g}@{lab}" for scen in
                ("heavy_beta", "heavy_poisson") for phi in phis
                for lab in ("aligned", "random", "abp")]
    v["V2_no_harm_all_static"] = {
        "PASS": all(v[k]["ci_lo"] >= -1e-9 for k in v2_cells)}
    v["V3_phi05_descriptive"] = {
        k: v[k] for k in
        (f"{scen}@0.5@abp" for scen in ("heavy_beta", "heavy_poisson"))}
    v["V4_inflow_scaling"] = {
        "PASS": all(
            float(np.mean(diffs[(scen, phi, "abp")]))
            > float(np.mean(diffs[(scen, phi, "aligned")]))
            for scen in ("heavy_beta", "heavy_poisson") for phi in phis)}
    v["V5_theorem_all_cells"] = {
        "gap_zero_all": all(c["gap_theorem"] == 0 for c in cells),
        "shortfall_le_cap_all": all(
            c["prod_shortfall"] <= c["G1_cap_discard"] for c in cells),
        "PASS": (all(c["gap_theorem"] == 0 for c in cells)
                 and all(c["prod_shortfall"] <= c["G1_cap_discard"]
                         for c in cells)),
    }
    cert = {}
    for scen in ("heavy_beta", "heavy_poisson"):
        cert[scen] = [float(np.mean(
            [by_key[(scen, phi, "abp", s)]["certified_capacity_loss"]
             for s in seeds])) for phi in phis]
    v["V6_certificate_scaling"] = {
        "cert_by_phi": cert,
        "PASS": all(all(b >= a - 1e-9 for a, b in zip(lst, lst[1:]))
                    for lst in cert.values()),
    }
    # ---- V7 audit ----
    r177, r182b = _anchor_maps()
    issues = []
    for c in cells:
        if c["label"] == "abp":
            ref = r182b.get((c["scenario"], c["phi"], c["seed"]))
        else:
            col = "base_slot0" if c["label"] == "aligned" \
                else "random_base"
            ref = r177.get((c["scenario"], c["phi"], c["seed"], col))
        if ref is None:
            issues.append(f"missing anchor {c['scenario']} {c['phi']} "
                          f"{c['label']} s{c['seed']}")
            continue
        if (c["G0_e2e"] != ref["e2e_success"]["aos_cqf"]
                or c["gb5g"] != ref["gb_total_5g"]):
            issues.append(
                f"anchor mismatch {c['scenario']} {c['phi']:g} "
                f"{c['label']} s{c['seed']}: G0 {c['G0_e2e']} vs "
                f"{ref['e2e_success']['aos_cqf']}, gb {c['gb5g']} vs "
                f"{ref['gb_total_5g']}")
    v["V7_audit_bitwise"] = {"issues": issues, "PASS": not issues}
    out["verdicts"] = v
    out["wall_s"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------------
# Stage B: light agent 1000 sf
# ---------------------------------------------------------------------------

def stage_b(seeds, sf, enforce):
    cells = {}
    for distribution in ("beta", "poisson"):
        combo = f"{distribution}_light"
        rows = []
        for seed in seeds:
            cell = _r189.run_agent_cell(distribution, "light", sf, seed)
            rows.append(cell)
        cells[combo] = rows
    out = {"sf": sf, "seeds": list(seeds), "cells_by_combo": cells}
    if not enforce:
        return out
    v = {}
    all_ok = True
    for combo, rows in cells.items():
        d = [c["e2e"]["A0_pollingxG1_fedf"]["success"]
             - c["e2e"]["A0_pollingxG0_hash"]["success"] for c in rows]
        ci = paired_ci(d)
        ok = ci["ci_lo"] >= -1e-9
        all_ok &= ok
        v[combo] = {"G1_minus_G0_e2e": ci, "PASS": ok}
    v["V8_light_1000sf_no_harm"] = {"PASS": bool(all_ok)}
    out["verdicts"] = v
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(
        ROOT / "artifacts/legacy_5g/logs" / "r191_fedf_stacking_fullgrid.json"))
    args = ap.parse_args()

    seeds = [42] if args.smoke else list(SEEDS)
    sf = 1000
    phis = (0.75,) if args.smoke else PHI_GRID
    enforce = not args.smoke

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sf": sf,
        "seeds": seeds,
        "smoke": bool(args.smoke),
        "note": "R191 read-only pre-registered stacking upgrade; "
                "production config/code unchanged",
        "reference": {
            "R177": "artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json",
            "R182b": "artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json",
            "R189": "artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json",
            "R190": "artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json",
        },
    }
    out_path = Path(args.out)

    print(f"=== Stage A: static full grid ({sf}sf x phi {phis} x seeds "
          f"{seeds}) ===", flush=True)
    payload["stage_a"] = stage_a(seeds, sf, phis, enforce)
    out_path.write_text(json.dumps(payload, indent=1, default=str),
                        encoding="utf-8")

    print(f"\n=== Stage B: light agent 1000sf (seeds {seeds}) ===",
          flush=True)
    payload["stage_b"] = stage_b(seeds, sf, enforce)
    out_path.write_text(json.dumps(payload, indent=1, default=str),
                        encoding="utf-8")

    if enforce:
        va = payload["stage_a"]["verdicts"]
        vb = payload["stage_b"]["verdicts"]
        print("\n--- verdicts ---", flush=True)
        for name in ("V1_composes_overload_domain", "V2_no_harm_all_static",
                     "V4_inflow_scaling", "V5_theorem_all_cells",
                     "V6_certificate_scaling", "V7_audit_bitwise"):
            print(f"  {name}: {'PASS' if va[name]['PASS'] else 'FAIL'}",
                  flush=True)
        print(f"  V8_light_1000sf_no_harm: "
              f"{'PASS' if vb['V8_light_1000sf_no_harm']['PASS'] else 'FAIL'}",
              flush=True)
        print(f"  V3 phi=0.5 descriptive: "
              f"{json.dumps(va['V3_phi05_descriptive'], default=str)[:200]}",
              flush=True)
    print(f"\nsaved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
