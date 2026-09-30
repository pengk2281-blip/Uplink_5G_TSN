"""R171 budget-load static mechanism re-gate (TCCN stage A, G1/G2/G7).

Context (from R170 = extensions/legacy_5g/tools/perturb_load_phase_control.py, registered in
reproduction/assumptions.py): the R155/R157/D5-D8/e2e chain was built on a
mixed generator whose offered load drifted +6.4~+25.0% with phi (Jensen:
periodic count used E[p] instead of E[1/p]) AND whose periodic flows were
all aligned at slot 0 (worst-case CG concentration).  R170 showed that at
budget-conserved load the phase-0 alignment, not "periodic structure" per
se, drives the 45-58% loss: random/jitter phase at phi=0.75 succeeds at
roughly the phi=0 rate.

R171 asks the follow-up question the reviewers will force (red-team Q2/Q3):
under the CORRECTED (budget) generator, does the static mechanism ceiling
(SRp = class-stagger + per-CG realloc, D5/R157) still recover the aligned-
slot loss -- and does it beat the "free remedy" of simply randomising
device phase (which needs no structure knowledge at all)?

Grid (300sf, static, bs_decoded, seed 42, heavy_beta/heavy_poisson):
  phi in {0 (anchor), 0.25, 0.5, 0.75, 1.0}
  columns (all budget_constant load):
    base_slot0    slot0_r155,   levers-off      (C1 aligned worst case)
    srp           stagger,      realloc         (D5 static mechanism ceiling)
    random_base   random_per_device, levers-off (free-remedy control)
    jitter_base   jitter,       levers-off      (phase-noise control)
  Offered load is phase-mode invariant, so all four columns are load-matched
  by construction within (scenario, phi).

Identity anchors (asserted):
  (a) phi=0 cells = production static anchors (5409 beta / 7231 poisson);
  (b) budget/slot0 @ phi=0.75 reproduces the R170 log cells (3085 beta /
      3286 poisson) -> same machinery, no drift;
  (c) audit offered == sim flow_counts on every cell.

Evidence: artifacts/legacy_5g/logs/perturb_load_phase_mech_recheck.json.
Read-only probe: production code/models untouched (R170 generator subclass +
R157 mechanism factory patches inside run_cell).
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
import contextlib
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r171"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reproduction.core import simulation_v4  # noqa: E402


def _load_probe(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r170 = _load_probe("perturb_load_phase_control_probe",
                    "perturb_load_phase_control.py")
_d5 = _r170._d5

run_cell = _r170.run_cell
LoadPhaseFlowGenerator = _r170.LoadPhaseFlowGenerator
R155_GB_PHI0 = _r170.R155_GB_PHI0

NUM_SUBFRAMES = 300
SEED = 42
SCENARIOS = [("heavy", "beta"), ("heavy", "poisson")]
PHI_GRID = (0.25, 0.5, 0.75, 1.0)

# R170 log anchors for reuse checks (budget/slot0 @ phi=0.75).
R170_BUDGET_SLOT0_075 = {"heavy_beta": 3085.0, "heavy_poisson": 3286.0}

# Legacy-era mechanism anchors (R157/D5, inflated legacy load @ phi=0.75).
LEGACY_SRP_075 = {"heavy_beta": 4937.0, "heavy_poisson": 5139.0}

COLUMNS = (
    ("base_slot0", "slot0_r155", False),
    ("srp", "stagger", True),
    ("random_base", "random_per_device", False),
    ("jitter_base", "jitter", False),
)


def mechanism_config(sim, phi: float, stagger: bool, realloc: bool,
                     partition: bool):
    """Per-phi copy of D5/R157 _mechanism_config (the original hard-codes
    module PHI=0.75 inside _event_slot_mean).  Verbatim semantics: stagger /
    realloc / partition computed from the realised periodic classes of the
    seeded budget generator and the actual phi value."""
    gen = sim.flow_generator
    n_periodic = len(gen._periodic_set)
    counts = {1: 0, 2: 0, 5: 0}
    for p in gen._device_periods.values():
        counts[int(p)] += 1
    me = (1.0 - phi) * sim.num_devices / sim.flow_generator.t_sub * 0.25
    per_class_sf = {p: counts[p] / float(p) for p in (1, 2, 5)}

    if stagger:
        demand_by_slot = {
            0: per_class_sf[1] + me,
            1: per_class_sf[2] + me,
            2: per_class_sf[5] + me,
            3: me,
        }
        cg_of_slot = {0: 1, 1: 2, 2: 3, 3: 0}
        demand_by_cg = {cg_of_slot[s]: d for s, d in demand_by_slot.items()}
        periodic_demand_by_cg = {
            1: per_class_sf[1], 2: per_class_sf[2], 3: per_class_sf[5],
        }
    else:
        periodic_sf = sum(per_class_sf.values())
        demand_by_cg = {
            1: periodic_sf + me,
            0: me, 2: me, 3: me,
        }
        periodic_demand_by_cg = {1: periodic_sf}

    ctu_counts = None
    if realloc:
        total = sum(demand_by_cg.values())
        raw = {i: max(1.0, 64.0 * d / total) for i, d in demand_by_cg.items()}
        ctu_counts = {i: int(round(v)) for i, v in raw.items()}
        drift = 64 - sum(ctu_counts.values())
        ctu_counts[max(ctu_counts, key=lambda i: raw[i])] += drift
        ctu_counts = {i: max(1, v) for i, v in ctu_counts.items()}

    cuts = None
    if partition:
        cuts = {}
        for cg_i, pd in periodic_demand_by_cg.items():
            base_ctu = ctu_counts.get(cg_i) if ctu_counts else None
            if base_ctu is None:
                base_ctu = 16
            share = pd / max(1e-9, pd + me)
            cut = int(round(base_ctu * share))
            cut = max(1, min(base_ctu - 1, cut))
            cuts[cg_i] = cut
    return cuts, ctu_counts, n_periodic


def run_column(scenario: str, distribution: str, sf: int, phi: float,
               phase_mode: str, realloc: bool, seed: int = SEED) -> dict:
    """One budget-load column via R170.run_cell (+ per-phi realloc config)."""
    key = f"{scenario}_{distribution}"
    if not realloc:
        return run_cell(scenario, distribution, sf, phi,
                        "budget_constant", phase_mode, seed=seed,
                        realloc=False, partition=False)
    # --- srp: per-phi stagger+realloc ---
    from reproduction.entrypoints import generate_paper_figures_v2 as gp
    from reproduction import fig67
    gp.seed_all(seed)
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public")
    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode="stagger", phase_seed=seed)
    sim.flow_generator = gen
    audit = _r170.audit_generator(gen, sf)
    cuts, ctu_counts, n_periodic = mechanism_config(
        sim, phi, stagger=True, realloc=True, partition=False)
    original_factory = simulation_v4.create_mcg_frameworks
    simulation_v4.create_mcg_frameworks = _d5.build_factory(
        cuts, ctu_counts, n_periodic)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1, success_metric="bs_decoded",
                paired_framework_randomness=True)
    finally:
        simulation_v4.create_mcg_frameworks = original_factory
    dg = results.get("diagnostics") or {}
    flow_lists = results.get("flow_counts") or []
    sim_offered = int(sum(flow_lists[0])) if flow_lists else None
    gb = float(results.get("gb_enhanced_total", 0))
    return {
        "scenario": key,
        "distribution": distribution,
        "phi": float(phi),
        "load_mode": "budget_constant",
        "phase_mode": phase_mode,
        "levers": {"stagger": True, "realloc": True, "partition": False},
        "seed": seed,
        "n_periodic": int(n_periodic),
        "audit": audit,
        "audit_matches_sim_offered": (audit["total"] == sim_offered),
        "sim_offered": sim_offered,
        "gb_total": gb,
        "mcg_total": float(results.get("mcg_no_gb_total", 0)),
        "scg_total": float(results.get("scg_total", 0)),
        "success_rate_pct": (100.0 * gb / audit["total"])
        if audit["total"] else None,
        "diag": {k: v for k, v in dg.items()
                 if isinstance(v, (int, float))},
        "partition_cuts": {str(k): int(v) for k, v in (cuts or {}).items()},
        "ctu_counts": {str(k): int(v) for k, v in (ctu_counts or {}).items()},
    }


def summarize(cells: list) -> dict:
    """Per-scenario rows: anchors, losses, recoveries, srp-vs-random."""
    by_key = {}
    for c in cells:
        by_key.setdefault(c["scenario"], []).append(c)
    summary = {}
    for key, cl in by_key.items():
        phi0 = next((c for c in cl if abs(c["phi"]) < 1e-9), None)
        gb0 = float(phi0["gb_total"]) if phi0 else None
        rows = {}
        for phi in PHI_GRID:
            sub = {c["phase_mode"] + ("_srp" if c.get("levers", {}).get("realloc") else ""): c
                   for c in cl if abs(c["phi"] - phi) < 1e-9}
            base = sub.get("slot0_r155")
            srp = sub.get("stagger_srp")
            rand = sub.get("random_per_device")
            jit = sub.get("jitter")
            if base is None or gb0 is None:
                continue
            r = {"gb0": float(gb0), "offered0": int(phi0["audit"]["total"])}
            for name, c in (("base_slot0", base), ("srp", srp),
                            ("random_base", rand), ("jitter_base", jit)):
                if c is None:
                    continue
                g = float(c["gb_total"])
                r[name + "_gb"] = g
                r[name + "_sr"] = round(float(c["success_rate_pct"] or 0), 2)
                r[name + "_offered"] = int(c["audit"]["total"])
            loss = float(gb0 - base["gb_total"])
            r["aligned_loss_pct"] = round(
                100.0 * (gb0 - base["gb_total"]) / gb0, 2)
            if srp is not None and loss > 0:
                r["srp_recovery_pct"] = round(
                    100.0 * (srp["gb_total"] - base["gb_total"]) / loss, 2)
                r["srp_vs_random_delta"] = round(
                    float(srp["gb_total"] - rand["gb_total"]), 2)
            if rand is not None and loss > 0:
                r["random_recovery_pct"] = round(
                    100.0 * (rand["gb_total"] - base["gb_total"]) / loss, 2)
            rows[str(phi)] = r
        summary[key] = rows
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sf = 40 if args.smoke else args.sf
    t_all = time.time()
    out = {
        "protocol": {
            "probe": "R171 budget-load static mechanism re-gate",
            "sf": sf, "seed": SEED, "metric": "bs_decoded",
            "load_mode": "budget_constant (R170 closed-form correction)",
            "columns": [c[0] for c in COLUMNS],
            "legacy_era_srp_phi075_ref": LEGACY_SRP_075,
        },
        "cells": [],
    }
    cells = []
    scenarios = SCENARIOS
    phis = list(PHI_GRID)
    if args.smoke:
        scenarios = [("heavy", "beta")]
        phis = [0.75]
    for scenario, distribution in scenarios:
        key = f"{scenario}_{distribution}"
        # phi=0 anchor (budget == production at phi=0)
        t0 = time.time()
        cell = run_cell(scenario, distribution, sf, 0.0,
                        "budget_constant", "slot0_r155", seed=SEED)
        cell["col"] = "phi0_anchor"
        cell["wall_s"] = round(time.time() - t0, 1)
        cells.append(cell)
        print(f"{key} phi=0 anchor: gb={cell['gb_total']:.0f} "
              f"offered={cell['audit']['total']} [{cell['wall_s']}s]",
              flush=True)
        for phi in phis:
            for col, phase_mode, realloc in COLUMNS:
                t0 = time.time()
                cell = run_column(scenario, distribution, sf, phi,
                                  phase_mode, realloc, seed=SEED)
                cell["col"] = col
                cell["wall_s"] = round(time.time() - t0, 1)
                cells.append(cell)
                print(f"{key} phi={phi:g} {col}: gb={cell['gb_total']:.0f} "
                      f"sr={cell['success_rate_pct']:.2f} "
                      f"offered={cell['audit']['total']} "
                      f"cuts={cell.get('ctu_counts')} [{cell['wall_s']}s]",
                      flush=True)
    out["cells"] = cells
    summary = summarize(cells)
    out["summary"] = summary

    # identity asserts (anchors are defined for the full sf=300 protocol)
    enforce = (sf == NUM_SUBFRAMES)
    ok = True
    for c in cells:
        if enforce and "identity_phi0" in c and not c["identity_phi0"]:
            ok = False
            print(f"IDENTITY-FAIL(A) {c['scenario']} phi0", flush=True)
        if not c["audit_matches_sim_offered"]:
            ok = False
            print(f"AUDIT-OFFER-MISMATCH {c['scenario']} phi={c['phi']:g} "
                  f"{c.get('col', '')}", flush=True)
    # budget/slot0 @ phi=0.75 reuse anchor vs R170 log
    for c in cells:
        if (enforce and c["col"] == "base_slot0"
                and abs(c["phi"] - 0.75) < 1e-9
                and c["scenario"] in R170_BUDGET_SLOT0_075):
            exp = R170_BUDGET_SLOT0_075[c["scenario"]]
            if abs(c["gb_total"] - exp) > 1e-6:
                ok = False
                print(f"R170-REUSE-FAIL {c['scenario']} gb={c['gb_total']} "
                      f"expected {exp}", flush=True)
            c["identity_r170_reuse"] = bool(abs(c["gb_total"] - exp) < 1e-6)
    out["identity_checked_at_full_sf"] = bool(enforce)
    out["identity_all_pass"] = bool(ok)

    print("\n=== R171 summary (budget load, static) ===")
    for key, rows in summary.items():
        print(f"--- {key} (gb0={rows.get('0.25', {}).get('gb0')}) ---")
        for phi, r in rows.items():
            print(
                f"  phi={phi:<4} base={r.get('base_slot0_gb'):.0f} "
                f"(sr {r.get('base_slot0_sr')}) "
                f"srp={r.get('srp_gb', float('nan')):.0f} "
                f"rec_srp={r.get('srp_recovery_pct', float('nan'))}% "
                f"random={r.get('random_base_gb', float('nan')):.0f} "
                f"rec_rand={r.get('random_recovery_pct', float('nan'))}% "
                f"srp-rand={r.get('srp_vs_random_delta', float('nan')):.0f}",
                flush=True)

    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_load_phase_mech_recheck.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nR171 total wall {time.time() - t_all:.0f}s; evidence -> "
          f"{out_path} (identity_all_pass={ok})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
