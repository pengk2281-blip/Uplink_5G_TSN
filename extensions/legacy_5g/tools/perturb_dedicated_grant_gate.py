"""R179: B1 deterministic dedicated-grant gate on the conserved regime (G6, third baseline).

G6 asks for >=3 baselines answering "why not a different access scheme / why not
dedicated grants" (red-team Q3, standard Sec.5.2/8.3/14.4).  R178 provided SCG and
MCG-no-GB inside the collision domain.  B1 is the deterministic dedicated-grant
(3GPP CG Type 1/2 style) zero-collision comparison: periodic demand is served by
guaranteed (dedicated) grants and never enters the shared GF collision domain.

The same-conserved-generator cell of the audit chain runs here with an overlay
that distinguishes two bracketing assumptions and an arrival-placement control:

  det_lo_align  - event flows keep the EXACT contention of the base aligned cell
                  (the inner GB framework still sees the periodic flows, so
                  periodic interference on events is unchanged), and every
                  generated periodic flow is additionally delivered error-free on
                  its configured grant at slot 0.  Isolates "remove periodic 5G
                  losses" while leaving both event contention and the aligned TSN
                  arrival profile unchanged.
  det_hi_align  - periodic flows are removed from the shared pool entirely
                  (dedicated grants carved out): events contend with the shared
                  pool to themselves, all periodics delivered at slot 0.
                  Brackets the optimistic resource read of dedicated grants.
  det_hi_bal    - same as det_hi_align, but each periodic device is deterministically
                  assigned a dedicated slot offset (device_id mod mcg_ctu_slots),
                  i.e. the idealised deterministic time-offset scheduler ("shi fen
                  cuo feng") with guaranteed grants.  Upper bound of the SRp family.

Grid: heavy_beta/heavy_poisson x phi {0, 0.5, 0.75, 1.0} x mode
{det_lo_align, det_hi_align, det_hi_bal} x seeds 42..46, 300 sf, phase = aligned
(slot0_r155).  At phi=0 the periodic set is empty so every mode must be bitwise
identical to the R173 base_slot0 phi=0 anchor (identity check).

PREREGISTERED VERDICTS (5-seed paired t-95% CI, main metric e2e aos_cqf):
  B1-1 (5G-side decomposition): with periodic 5G losses removed at fixed event
      contention (det_lo_align vs its phi0), any remaining aligned e2e loss at
      phi 0.75/1.0 is attributable to the TSN arrival burstiness (slot-0
      alignment), not to 5G collisions of periodic flows.
  B1-2 (dedicated grant alone is not the fix): det_lo_align aligned e2e stays
      significantly below det_hi_bal (and below the phi0 anchor at high phi)
      if B1-1 loss is significant; the collapse is only fully removed when the
      arrival profile is spread (det_hi_bal ~= phi0 anchor level).
  B1-3 (deterministic ceiling): det_hi_bal is >= SRp (R173/R177 aligned rows) at
      the same cells (CI-inclusive), i.e. it dominates every contention-based
      repair and defines the deterministic upper bound of the aligned domain.
  B1-4 (dedicated carve-out benefit): det_hi_align - det_lo_align > 0 quantifies
      the event-side gain of removing periodic interference from the shared pool.

Evidence: artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json.  Read-only probe (overlay on
cloned flows, production code untouched).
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
import io
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

from reproduction.core import simulation_v4
from reproduction.entrypoints import generate_paper_figures_v2 as gp

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
NUM_SF = 300
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
PHI_GRID = (0.0, 0.5, 0.75, 1.0)
MODES = ("det_lo_align", "det_hi_align", "det_hi_bal")
MAIN = "aos_cqf"


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _ci95(xs):
    n = len(xs)
    m = mean(xs)
    s = stdev(xs) if n > 1 else 0.0
    h = (T95[n - 1] * s / math.sqrt(n)) if n > 1 else 0.0
    return m, h


def _guarantee_periodic(flow, sf_idx, slot, slot_dur_ms, t_frame, inner,
                        flow_type_name, r142, params):
    """Build a guaranteed (dedicated-grant) success record for one periodic flow.

    The flow is delivered on its configured dedicated slot `slot` inside the
    current subframe with the same latency accounting as a collision-free GF
    success: wait (Eq.4 via inner._calculate_wait_time on a snapshot whose
    generation is placed at `slot`) + 1 transmission slot.
    """
    snap = copy.deepcopy(flow)
    snap.generation_time = (sf_idx * t_frame + int(slot)) * slot_dur_ms
    wait = inner._calculate_wait_time(snap, sf_idx)
    latency = wait + 1
    snap.is_received_at_bs = True
    res = simulation_v4.TransmissionResult(
        flow_id=flow.flow_id,
        device_id=flow.device_id,
        success=True,
        latency_slots=int(latency),
        stage="gf",
        cg_id=0,
        repetition=1,
        flow_snapshot=snap,
    )
    tsn_flow = gp._fig8_tsn_flow_from_result(params, res)
    meta = {
        "stage": "gf",
        "latency_slots": int(latency),
        "flow_type": flow_type_name(snap.flow_type.value),
        "deadline": float(snap.deadline),
        "hop": int(r142._tsn_hop_slots(snap)),
    }
    return res, tsn_flow, meta


def run_det_cell(scenario: str, distribution: str, sf: int, phi: float,
                 mode: str, seed: int, gen_wrapper, audit_generator,
                 flow_type_name, r142) -> dict:
    from reproduction import fig67
    gp.seed_all(seed)
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public")
    gen = gen_wrapper.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode="slot0_r155", phase_seed=seed)
    sim.flow_generator = gen
    audit = audit_generator(gen, sf)
    params = sim.params
    slot_dur_ms = params.slot_duration_ms
    t_frame = int(params.T_frame)
    mcg_ctu = int(params.mcg_ctu_slots)
    frameworks = simulation_v4.create_mcg_frameworks(
        params, sim.channel_model, sim.frame_structure, sim.sic_decoder)
    inner = frameworks["gb_enhanced"]
    arrivals = [[] for _ in range(sf)]
    bucket = {"zero_margin": 0, "out_of_window": 0,
              "periodic_guaranteed": 0, "periodic_dropped": 0}
    events_success = 0
    periodic_set = set(getattr(gen, "_periodic_set", set()))
    t0 = time.time()
    try:
        for sf_idx in range(sf):
            flows_data = gen.generate_flows(sf_idx, sf)
            if not flows_data:
                continue
            event_pairs = [(d, f) for d, f in flows_data
                           if d.device_id not in periodic_set]
            periodic_pairs = [(d, f) for d, f in flows_data
                              if d.device_id in periodic_set]
            # event contention set depends on the mode
            if mode == "det_lo_align":
                inner_pairs = flows_data
            else:  # det_hi_* : periodics leave the shared pool
                inner_pairs = event_pairs
            access_rng_state = np.random.get_state()
            if inner_pairs:
                devs, fls = zip(*inner_pairs)
                flows_gb = simulation_v4._clone_flows(list(fls))
                np.random.set_state(access_rng_state)
                res, _stats = inner.process_subframe(list(devs), flows_gb, sf_idx)
                np.random.set_state(access_rng_state)
                ev_flows = [f for _d, f in event_pairs]
                events_success += simulation_v4.fig67_success_count(
                    ev_flows, res, slot_dur_ms, "bs_decoded")
                best = gp._best_transmission_results(res)
                for result in best.values():
                    snap = getattr(result, "flow_snapshot", None)
                    if snap is None:
                        continue
                    # exclude periodic real outcomes (lo mode runs them through
                    # the shared pool; their delivery is replaced by the
                    # guaranteed dedicated-grant record below).  Event results,
                    # including cross-subframe GB orphans (snapshot not in this
                    # subframe's flow list), are all collected.
                    if snap.device_id in periodic_set:
                        continue
                    tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
                    if tsn_flow is None:
                        bucket["zero_margin"] += 1
                        continue
                    meta = {
                        "stage": getattr(result, "stage", "?"),
                        "latency_slots": int(getattr(result, "latency_slots", 0)),
                        "flow_type": flow_type_name(
                            snap.flow_type.value if snap is not None else -1),
                        "deadline": float(snap.deadline)
                                   if snap is not None else -1.0,
                        "hop": int(r142._tsn_hop_slots(snap))
                               if snap is not None else 1,
                    }
                    tsn_flow._5g_meta = meta
                    entry_slot = int(round(
                        tsn_flow.generation_time / slot_dur_ms))
                    entry_subframe = entry_slot // t_frame
                    if 0 <= entry_subframe < sf:
                        arrivals[entry_subframe].append(tsn_flow)
                    else:
                        bucket["out_of_window"] += 1
            # guaranteed dedicated-grant delivery of every periodic flow
            for _d, f in periodic_pairs:
                slot = 0 if mode != "det_hi_bal" else (f.device_id % mcg_ctu)
                res_g, tsn_flow, meta = _guarantee_periodic(
                    f, sf_idx, slot, slot_dur_ms, t_frame, inner,
                    flow_type_name, r142, params)
                bucket["periodic_guaranteed"] += 1
                if tsn_flow is None:
                    bucket["periodic_dropped"] += 1
                    bucket["zero_margin"] += 1
                    continue
                tsn_flow._5g_meta = meta
                entry_slot = int(round(tsn_flow.generation_time / slot_dur_ms))
                entry_subframe = entry_slot // t_frame
                if 0 <= entry_subframe < sf:
                    arrivals[entry_subframe].append(tsn_flow)
                else:
                    bucket["out_of_window"] += 1
    finally:
        pass
    elapsed = time.time() - t0
    e2e = {}
    for scheduler in ("cqf", "aos_cqf"):
        e2e[scheduler] = r142.e2e_replay(params, arrivals, scheduler)
    gb_total_5g = int(events_success) + bucket["periodic_guaranteed"]
    return {
        "scenario": f"{scenario}_{distribution}",
        "distribution": distribution,
        "phi": float(phi),
        "mode": mode,
        "seed": int(seed),
        "n_periodic": int(getattr(gen, "_n_periodic", 0)),
        "audit": audit,
        "gb_total_5g": int(gb_total_5g),
        "events_5g_success": int(events_success),
        "periodic_guaranteed": int(bucket["periodic_guaranteed"]),
        "periodic_dropped": int(bucket["periodic_dropped"]),
        "n_arrivals_tsn": int(sum(len(b) for b in arrivals)),
        "zero_margin": int(bucket["zero_margin"]),
        "out_of_window": int(bucket["out_of_window"]),
        "e2e_success": {s_: int(e2e[s_]["success"]) for s_ in ("cqf", "aos_cqf")},
        "wall_s": round(elapsed, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phi-subset", type=str, default="",
                    help="comma list to run a phi subset (dev use)")
    args = ap.parse_args()
    r170 = _load_tool("perturb_load_phase_control_probe",
                      "perturb_load_phase_control.py")
    r142 = _load_tool("r142_probe", "r142_fig8_e2e_decomposition.py")
    gen_wrapper = r170.LoadPhaseFlowGenerator
    audit_generator = r170.audit_generator
    flow_type_name = r142.flow_type_name
    sf = 40 if args.smoke else args.sf
    seeds = (42,) if args.smoke else SEEDS
    scen = (("heavy", "beta"),) if args.smoke else SCENARIOS
    modes = MODES
    phis = [float(x) for x in args.phi_subset.split(",")] \
        if args.phi_subset else list(PHI_GRID)
    issues = []
    cells = []
    t_all = time.time()
    for seed in seeds:
        for scenario, distribution in scen:
            for phi in phis:
                block = {}
                for mode in modes:
                    c = run_det_cell(scenario, distribution, sf, phi, mode,
                                     seed, gen_wrapper, audit_generator,
                                     flow_type_name, r142)
                    cells.append(c)
                    block[mode] = c
                    print("seed=%d %s phi=%g mode=%s: 5G=%d e2e=%d "
                          "n_arr=%d (%.0fs)" % (
                              int(seed), c["scenario"], phi, mode,
                              c["gb_total_5g"], c["e2e_success"][MAIN],
                              c["n_arrivals_tsn"], c["wall_s"]), flush=True)
                audits = [c["audit"] for c in block.values()]
                for k in ("total", "periodic_total", "event_total"):
                    ref = audits[0][k]
                    for mode, c in block.items():
                        if c["audit"][k] != ref:
                            issues.append(
                                "audit parity fail seed=%d %s phi=%g "
                                "mode=%s key=%s" % (
                                    int(seed), scenario + "_" + distribution,
                                    phi, mode, k))
                for mode, c in block.items():
                    if c["audit"]["periodic_total"] != \
                            c["periodic_guaranteed"]:
                        issues.append(
                            "periodic guarantee count mismatch seed=%d %s "
                            "phi=%g mode=%s guaranteed=%d audit_periodic=%d"
                            % (int(seed), scenario + "_" + distribution, phi,
                               mode, c["periodic_guaranteed"],
                               c["audit"]["periodic_total"]))
    # conservation vs same-seed phi0 anchor (per mode)
    for c in cells:
        if abs(c["phi"]) < 1e-9:
            continue
        anch = next((x for x in cells if x["scenario"] == c["scenario"]
                     and abs(x["phi"]) < 1e-9
                     and x["mode"] == c["mode"]
                     and x["seed"] == c["seed"]), None)
        if anch is None:
            issues.append("phi0 anchor missing %s mode=%s seed=%d" % (
                c["scenario"], c["mode"], c["seed"]))
            continue
        dev = (c["audit"]["mean_per_sf"] - anch["audit"]["mean_per_sf"]) \
            / anch["audit"]["mean_per_sf"]
        c["budget_dev_vs_phi0"] = float(dev)
    # identity vs R173 base_slot0 phi=0 anchor (same driver, 300 sf)
    if sf == NUM_SF:
        r173 = json.load(io.open(ROOT / "artifacts/legacy_5g/logs"
                                 / "perturb_static_e2e_gate_multiseed.json",
                                 encoding="utf-8"))
        for c in cells:
            if abs(c["phi"]) >= 1e-9:
                continue
            refs = [x for x in r173["cells"]
                    if x["scenario"] == c["scenario"]
                    and abs(x["phi"]) < 1e-9
                    and x["col"] == "base_slot0"
                    and x["seed"] == c["seed"]]
            if not refs:
                continue
            ref = refs[0]
            ok5 = abs(c["gb_total_5g"] - ref["gb_total_5g"]) < 1e-6
            oke2 = c["e2e_success"][MAIN] == ref["e2e_success"][MAIN]
            c["identity_vs_r173_phi0"] = bool(ok5 and oke2)
            if not (ok5 and oke2):
                issues.append(
                    "phi0 identity fail seed=%d %s mode=%s 5G %d!=%d "
                    "e2e %d!=%d" % (
                        c["seed"], c["scenario"], c["mode"],
                        c["gb_total_5g"], ref["gb_total_5g"],
                        c["e2e_success"][MAIN], ref["e2e_success"][MAIN]))
    out = {
        "protocol": {
            "probe": "R179 B1 deterministic dedicated-grant gate (G6 third "
                     "baseline; CG Type 1/2 style zero-collision upper bound)",
            "sf": sf, "seeds": list(seeds), "generator": "budget_constant (R170)",
            "phis": list(phis), "modes": list(modes),
            "phase": "slot0_r155 (aligned); det_hi_bal adds per-device "
                     "deterministic slot offsets",
            "metric": "gb_total_5g / e2e_success[aos_cqf]",
            "tool": "extensions/legacy_5g/tools/perturb_dedicated_grant_gate.py",
            "generated": datetime.now().isoformat(timespec="seconds"),
        },
        "cells": cells, "issues": issues,
        "identity_all_pass": not issues,
        "wall_total_s": round(time.time() - t_all, 1),
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_dedicated_grant_gate.json"
    io.open(out_path, "w", encoding="utf-8").write(
        json.dumps(out, indent=1, default=str))
    print("R179 wrote %s (%d cells, %d issues, wall %.0fs)" % (
        out_path, len(cells), len(issues), out["wall_total_s"]), flush=True)
    for msg in issues:
        print("ISSUE: " + msg, flush=True)
    for sc_key in ("heavy_beta", "heavy_poisson"):
        print("== %s (e2e aos_cqf, 5-seed means)" % sc_key, flush=True)
        for mode in MODES:
            row = []
            for phi in PHI_GRID:
                xs = [c["e2e_success"][MAIN] for c in cells
                      if c["scenario"] == sc_key and c["mode"] == mode
                      and abs(c["phi"] - phi) < 1e-9]
                if xs:
                    m, h = _ci95(xs)
                    row.append("%g:%.0f+-%.0f" % (phi, m, h))
            print(" %-13s | %s" % (mode, " | ".join(row)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
