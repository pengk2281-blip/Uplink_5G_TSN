"""R187 WCTT-bound tightness probe (pre-registered).

Validates the W1/W2/W3 propositions of
docs/design/legacy_5g/wctt_bound_derivation_R187.md against the production e2e pipeline:

  W-V1 (bound holds):   for every balance4/DBP cell, the measured
       per-flow gateway wait  W_m = injection_slot - gateway_arrival_slot
       satisfies  max W_m <= W2_bound,  where
       W2_bound = ceil(lambda_tot/(K*C))*K + K - 1  (slots),
       K = mcg_ctu_slots = 4 (phase spread), C = tsn_queue_size = 3
       (gateway per-slot capacity), lambda_tot = audit mean arrivals per
       subframe (all flows).  Asserted per cell, zero violations allowed.
  W-V2 (aligned blow-up trend):  base_slot0 cells' W distribution shifts
       right with phi; at phi>=0.75 the P99 W >= 3x the W2 bound
       (finite-window trend evidence for W1's unboundedness, honestly
       labelled as trend, not proof).
  W-V3 (tightness):  balance4 cells' P99 W / W2_bound <= 1.5.
  W-V4 (identity):  5G-side gb totals of the replayed cells match the
       R182 official JSON (artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json)
       bit-exactly for the same (scenario, phi, seed) under balance4.

Method: reuse perturb_load_phase_control.run_cell for the 5G stage
(static track, budget_constant), then collect per-flow TSN arrivals with
gp._best_transmission_results -> gp._fig8_tsn_flow_from_result (R168
semantics) and replay the gateway with an instrumented version of
fig910's carry_gateway_pending branch that records W_m per injected
flow (injection slot - gateway arrival slot, both in absolute slots).

Grid (smoke 12 cells / full 60 cells): heavy_{beta,poisson} x
phi {0, 0.5, 0.75, 1.0} x seed {42,43,44} x phase {balance4, slot0_r155}.
Read-only probe; production untouched.  Evidence ->
artifacts/legacy_5g/logs/perturb_wctt_bound_probe.json.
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
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.fig910 import (  # noqa: E402
    _gateway_arrival_slot,
    _is_stale_by_deadline,
    _select_batch_unbiased,
    _tsn_hop_slots,
)


def _load_tool(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, tool_path(filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_lpc = _load_tool("lpc_r187", "perturb_load_phase_control.py")

SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
PHIS = (0.0, 0.5, 0.75, 1.0)
SEEDS = (42, 43, 44)
PHASES = ("balance4", "slot0_r155")


def collect_arrivals(sim, gen, sf: int):
    """R168 semantics: run one gb_enhanced rollout, collect TSN arrivals."""
    from reproduction.core import simulation_v4
    from reproduction import fig67 as _fig67  # noqa: F401

    # one more rollout via the sim's comparison machinery is wasteful;
    # instead drive process_subframe directly, mirroring run_cell's
    # gb_enhanced track (R67c RNG discipline: seed per cell already set
    # by build_sim inside run_cell).
    # We re-run run_cell and hook arrivals by monkeypatching
    # _add-fig8-style collection is NOT part of run_cell, so we redo the
    # rollout here with the same generator state semantics: reset + replay.
    gen.reset()
    frameworks = simulation_v4.create_mcg_frameworks(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder)
    arrivals = [[] for _ in range(sf)]
    for sf_idx in range(sf):
        flows_data = gen.generate_flows(sf_idx, sf)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices, flows = list(devices), list(flows)
        with contextlib.redirect_stdout(io.StringIO()):
            tx_results, _stats = frameworks["gb_enhanced"].process_subframe(
                devices, flows, sf_idx)
        best = gp._best_transmission_results(tx_results)
        for result in best.values():
            tsn_flow = gp._fig8_tsn_flow_from_result(sim.params, result)
            if tsn_flow is None:
                continue
            entry_slot = int(round(
                tsn_flow.generation_time / sim.params.slot_duration_ms))
            entry_subframe = entry_slot // sim.params.T_frame
            if 0 <= entry_subframe < sf:
                arrivals[entry_subframe].append(tsn_flow)
    return arrivals


def replay_gateway_wait(params, arrivals, gw_cap_mult: int = 1):
    """Instrumented carry_gateway_pending replay; returns per-flow W list."""
    gateway_capacity = params.tsn_queue_size * gw_cap_mult
    arrivals_by_slot = {}
    max_arrival_slot = 0
    for batch in arrivals:
        for flow in batch:
            ga = _gateway_arrival_slot(flow, params)
            arrivals_by_slot.setdefault(ga, []).append(flow)
            max_arrival_slot = max(max_arrival_slot, ga)
    pending = []
    waits = []
    max_deadline_slots = max(
        (int(np.ceil(f.deadline / params.slot_duration_ms))
         for b in arrivals for f in b),
        default=params.T_frame,
    )
    for slot in range(max_arrival_slot + max_deadline_slots + 1):
        new = arrivals_by_slot.get(slot, [])
        if new:
            pending.extend(sorted(new, key=lambda f: f.flow_id))
        if not pending:
            continue
        cap = gateway_capacity * params.T_frame
        if len(pending) > cap:
            pending = pending[:cap]
        if not pending:
            continue
        fresh = [f for f in pending
                 if not _is_stale_by_deadline(f, slot, params)]
        pending = fresh
        if not pending:
            continue
        batch_sel = _select_batch_unbiased(pending, gateway_capacity, slot)
        if not batch_sel:
            continue
        sel_ids = {f.flow_id for f in batch_sel}
        pending = [f for f in pending if f.flow_id not in sel_ids]
        for f in batch_sel:
            ga = _gateway_arrival_slot(f, params)
            waits.append(slot - ga)
    return waits


def w2_bound(params, lambda_tot_per_sf: float) -> int:
    K = int(params.mcg_ctu_slots)
    C = int(params.tsn_queue_size)
    return int(np.ceil(lambda_tot_per_sf / (K * C)) * K + K - 1)


def run_cell_w(scenario, distribution, sf, phi, phase, seed):
    cell = _lpc.run_cell(scenario, distribution, sf, phi,
                         "budget_constant", phase, seed=seed)
    # re-build the sim+gen to collect arrivals (run_cell already consumed
    # the rollout; rebuild resets identically because build_sim reseeds).
    sim = _lpc.build_sim(scenario, distribution, sf, seed=seed)
    gen = _lpc.LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode=phase, phase_seed=seed)
    sim.flow_generator = gen
    arrivals = collect_arrivals(sim, gen, sf)
    waits = replay_gateway_wait(sim.params, arrivals)
    lam = cell["audit"]["mean_per_sf"]
    bound = w2_bound(sim.params, lam)
    w = np.asarray(waits, dtype=float) if waits else np.array([0.0])
    return {
        "scenario": cell["scenario"],
        "phi": float(phi),
        "phase": phase,
        "seed": seed,
        "gb_total_5g": cell["gb_total"],
        "lambda_tot_per_sf": lam,
        "w2_bound_slots": bound,
        "n_injected": len(waits),
        "W_max": float(w.max()),
        "W_p50": float(np.percentile(w, 50)),
        "W_p99": float(np.percentile(w, 99)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 60 if args.smoke else args.sf
    phis = (0.0, 0.75) if args.smoke else PHIS
    seeds = (42,) if args.smoke else SEEDS

    out = {
        "protocol": {
            "probe": "R187 WCTT bound tightness (W1/W2/W3)",
            "sf": sf, "seeds": list(seeds),
            "phases": list(PHASES),
            "doc": "docs/design/legacy_5g/wctt_bound_derivation_R187.md",
        },
        "cells": [],
        "verdicts": {},
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    t0 = time.time()
    r182 = json.loads(
        (ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_gate.json")
        .read_text(encoding="utf-8"))
    r182_by = {(c["scenario"], c["phi"], c["seed"]): c["gb_total_5g"]
               for c in r182["cells"] if c["phase_mode"] == "balance4"}

    issues = []
    bal_cells, slot0_cells = [], []
    for scenario, distribution in SCENARIOS:
        for phi in phis:
            for phase in PHASES:
                for seed in seeds:
                    c = run_cell_w(scenario, distribution, sf, phi,
                                   phase, seed)
                    c["wall_s"] = round(time.time() - t0, 1)
                    out["cells"].append(c)
                    (bal_cells if phase == "balance4"
                     else slot0_cells).append(c)
                    if phase == "balance4":
                        ref = r182_by.get((c["scenario"], phi, seed))
                        c["identity_r182"] = (
                            ref is not None
                            and ref == c["gb_total_5g"])
                        if ref is not None and ref != c["gb_total_5g"]:
                            issues.append(
                                f"identity {c['scenario']} phi={phi:g} "
                                f"seed={seed}: {c['gb_total_5g']} vs {ref}")
                    print(f"{c['scenario']} phi={phi:g} {phase} s{seed}: "
                          f"gb={c['gb_total_5g']:.0f} lam={c['lambda_tot_per_sf']:.1f} "
                          f"bound={c['w2_bound_slots']} "
                          f"Wmax={c['W_max']:.0f} Wp99={c['W_p99']:.0f} "
                          f"n={c['n_injected']}", flush=True)

    # verdicts
    v1 = all(c["W_max"] <= c["w2_bound_slots"] for c in bal_cells)
    v3_ratio = [c["W_p99"] / c["w2_bound_slots"] for c in bal_cells]
    v3 = all(r <= 1.5 for r in v3_ratio)
    v2 = True
    v2_rows = []
    for scen in ("heavy_beta", "heavy_poisson"):
        for phi in phis:
            if phi < 0.75:
                continue
            rows = [c for c in slot0_cells
                    if c["scenario"] == scen and c["phi"] == phi]
            if rows:
                blown = any(c["W_p99"] >= 3 * c["w2_bound_slots"]
                            for c in rows)
                v2_rows.append((scen, phi, blown))
                v2 = v2 and blown
    v4 = all(c.get("identity_r182", False) for c in bal_cells
             if (c["scenario"], c["phi"], c["seed"]) in r182_by)
    out["verdicts"] = {
        "W-V1_bound_holds": v1,
        "W-V2_aligned_blowup_trend": v2,
        "W-V3_tightness_p99_over_bound": {
            "max_ratio": float(max(v3_ratio)) if v3_ratio else None,
            "pass": v3,
        },
        "W-V4_identity_vs_r182": v4,
        "v2_rows": [{"scenario": s, "phi": p, "blown": b}
                    for s, p, b in v2_rows],
    }
    out["issues"] = issues
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_wctt_bound_probe.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["verdicts"], indent=1))
    print(f"evidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
