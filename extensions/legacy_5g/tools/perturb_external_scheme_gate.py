# -*- coding: utf-8 -*-
"""R178: external access-scheme baselines on the conserved regime (G6, first pair).

The template-B gate G6 requires >=2 external baselines that answer "why not a
different access scheme?".  SCG-GF-NOMA (single configured grant) and MCG-GF-
NOMA without GB are the two alternative access schemes from the reproduced
literature (paper Fig.6/7/8 families), evaluated HERE on the same conserved
(budget_constant) generator, same phase controls, same seeds and the same e2e
TSN replay as the gb_enhanced audit chain (R172/R173/R176/R177) - i.e. a
same-generator, same-metric external comparison that the paper's own numbers
do not provide for the mixed periodic+event regime.

Grid: heavy_beta/heavy_poisson x phi {0, 0.5, 0.75, 1.0} x scheme
{scg, mcg_no_gb, gb_enhanced} x phase {slot0_r155 (aligned), random_per_device};
phi=0 runs the aligned phase only (anchor).  Seeds 42..46, 300 sf.
gb_enhanced cells are bitwise-identity-checked against R173 (same driver);
scg/mcg_no_gb have no archived cells (first measurement of those schemes under
the conserved generator) -> structural checks only (audit parity across
schemes in a block, conservation vs same-seed phi0 anchor).

PREREGISTERED VERDICTS (5-seed paired t-95% CI, main metric e2e aos_cqf):
  E1: the aligned collapse (base loss vs phi0) is not specific to gb_enhanced:
      significant in scg and mcg_no_gb at phi=0.75/1.0 as well;
  E2: in the aligned domain at phi=0.75, gb_enhanced + SRp (existing R173 rows,
      this probe stores gb_enhanced slot0/random for pairing only) is compared
      against scg/mcg_no_gb aligned in the same (sc, phi) block;
  E3: structure-blind random phase stays a free remedy in every scheme
      (random aligned-loss-free vs phi0, CI-inclusive);
  E4: full cross-scheme table is reported (gb row = R173 anchor) to fix the
      "why not SCG/MCG" question with numbers.

Evidence: artifacts/legacy_5g/logs/perturb_external_scheme_gate.json.  Read-only probe.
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
import io
import json
import math
import sys
import time
import types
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
SCHEMES = ("scg", "mcg_no_gb", "gb_enhanced")
PHASE_ALIGNED = "slot0_r155"
PHASE_RANDOM = "random_per_device"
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


def run_scheme_cell(scenario: str, distribution: str, sf: int, phi: float,
                    scheme: str, phase_mode: str, seed: int,
                    gen_wrapper, audit_generator, flow_type_name, r142) -> dict:
    """One conserved-load cell for an access framework (scg/mcg_no_gb/gb_enhanced)."""
    from reproduction import fig67
    gp.seed_all(seed)
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public")
    gen = gen_wrapper.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode=phase_mode, phase_seed=seed)
    sim.flow_generator = gen
    audit = audit_generator(gen, sf)
    params = sim.params
    frameworks = simulation_v4.create_mcg_frameworks(
        params, sim.channel_model, sim.frame_structure, sim.sic_decoder)
    inner = frameworks[scheme]
    arrivals = [[] for _ in range(sf)]
    bucket = {"zero_margin": 0, "out_of_window": 0}
    flow_meta: dict = {}
    gb_total = 0
    orig_process = inner.process_subframe

    def _patched(self, devices, flows, sf_idx, action_dicts=None):
        nonlocal gb_total
        try:
            res, stats = orig_process(devices, flows, sf_idx, action_dicts)
        except TypeError:
            # schemes without an action_dicts parameter (e.g. scg / mcg_no_gb)
            res, stats = orig_process(devices, flows, sf_idx)
        gb_total += simulation_v4.fig67_success_count(
            flows, res, params.slot_duration_ms, "bs_decoded")
        best = gp._best_transmission_results(res)
        for result in best.values():
            snap = getattr(result, "flow_snapshot", None)
            tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
            if tsn_flow is None:
                bucket["zero_margin"] += 1
                continue
            meta = {
                "stage": getattr(result, "stage", "?"),
                "latency_slots": int(getattr(result, "latency_slots", 0)),
                "flow_type": flow_type_name(
                    snap.flow_type.value if snap is not None else -1),
                "deadline": float(snap.deadline) if snap is not None else -1.0,
                "hop": int(r142._tsn_hop_slots(snap))
                       if snap is not None else 1,
            }
            tsn_flow._5g_meta = meta
            entry_slot = int(round(
                tsn_flow.generation_time / params.slot_duration_ms))
            entry_subframe = entry_slot // params.T_frame
            if 0 <= entry_subframe < sf:
                arrivals[entry_subframe].append(tsn_flow)
                flow_meta[int(result.flow_id)] = meta
            else:
                bucket["out_of_window"] += 1
        return res, stats

    inner.process_subframe = types.MethodType(_patched, inner)
    t0 = time.time()
    try:
        for sf_idx in range(sf):
            flows_data = gen.generate_flows(sf_idx, sf)
            if not flows_data:
                continue
            devices, flows_list = zip(*flows_data)
            access_rng_state = np.random.get_state()
            flows_gb = simulation_v4._clone_flows(list(flows_list))
            np.random.set_state(access_rng_state)
            inner.process_subframe(list(devices), flows_gb, sf_idx)
            np.random.set_state(access_rng_state)
    finally:
        inner.process_subframe = orig_process
    elapsed = time.time() - t0
    e2e = {}
    for scheduler in ("cqf", "aos_cqf"):
        e2e[scheduler] = r142.e2e_replay(params, arrivals, scheduler)
    return {
        "scenario": f"{scenario}_{distribution}",
        "distribution": distribution,
        "phi": float(phi),
        "scheme": scheme,
        "phase_mode": phase_mode,
        "seed": int(seed),
        "n_periodic": int(getattr(gen, "_n_periodic", 0)),
        "audit": audit,
        "gb_total_5g": int(gb_total),
        "n_arrivals_tsn": int(sum(len(b) for b in arrivals)),
        "zero_margin": int(bucket["zero_margin"]),
        "out_of_window": int(bucket["out_of_window"]),
        "e2e_success": {s_: int(e2e[s_]["success"]) for s_ in ("cqf", "aos_cqf")},
        "wall_s": round(elapsed, 1),
    }



def _reprocess() -> int:
    """Recompute gb_enhanced identity checks against R173 from the saved cells."""
    path = ROOT / "artifacts/legacy_5g/logs" / "perturb_external_scheme_gate.json"
    d = json.load(io.open(path, encoding="utf-8"))
    r173 = json.load(io.open(ROOT / "artifacts/legacy_5g/logs"
                             / "perturb_static_e2e_gate_multiseed.json",
                             encoding="utf-8"))
    issues = [m for m in d.get("issues", []) if not m.startswith("gb identity")]
    for c in d["cells"]:
        c.pop("identity_vs_r173", None)
        if c["scheme"] != "gb_enhanced":
            continue
        phik = 0.0 if abs(c["phi"]) < 1e-9 else c["phi"]
        ref_col = ("base_slot0" if c["phase_mode"] == PHASE_ALIGNED
                   else "random_base")
        refs = [x for x in r173["cells"]
                if x["scenario"] == c["scenario"] and abs(x["phi"] - phik)
                < 1e-9 and x["col"] == ref_col and x["seed"] == c["seed"]]
        if not refs:
            continue
        ref = refs[0]
        ok5 = abs(c["gb_total_5g"] - ref["gb_total_5g"]) < 1e-6
        oke2 = c["e2e_success"][MAIN] == ref["e2e_success"][MAIN]
        c["identity_vs_r173"] = bool(ok5 and oke2)
        if not (ok5 and oke2):
            issues.append("gb identity fail seed=%d %s phi=%g phase=%s "
                          "5G %d!=%d e2e %d!=%d" % (
                              c["seed"], c["scenario"], c["phi"],
                              c["phase_mode"], c["gb_total_5g"],
                              ref["gb_total_5g"], c["e2e_success"][MAIN],
                              ref["e2e_success"][MAIN]))
    d["issues"] = issues
    d["identity_all_pass"] = not issues
    d["protocol"]["identity_reprocessed"] = True
    io.open(path, "w", encoding="utf-8").write(
        json.dumps(d, indent=1, default=str))
    print("reprocessed identity: issues=%d all_pass=%s" % (
        len(issues), d["identity_all_pass"]))
    for m in issues:
        print("ISSUE: " + m, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reprocess", action="store_true",
                    help="recompute gb identity from the saved log")
    args = ap.parse_args()
    if args.reprocess:
        return _reprocess()
    r172 = _load_tool("perturb_static_e2e_gate", "perturb_static_e2e_gate.py")
    _r170 = _load_tool("perturb_load_phase_control_probe",
                       "perturb_load_phase_control.py")
    r142 = _load_tool("r142_probe", "r142_fig8_e2e_decomposition.py")
    gen_wrapper = _r170.LoadPhaseFlowGenerator
    audit_generator = _r170.audit_generator
    flow_type_name = r142.flow_type_name
    sf = 40 if args.smoke else args.sf
    seeds = (42,) if args.smoke else SEEDS
    scen = (("heavy", "beta"),) if args.smoke else SCENARIOS
    schemes = ("scg", "mcg_no_gb") if args.smoke else SCHEMES
    issues = []
    cells = []
    t_all = time.time()
    for seed in seeds:
        for scenario, distribution in scen:
            for phi in PHI_GRID:
                phases = (PHASE_ALIGNED,) if abs(phi) < 1e-9 else \
                    (PHASE_ALIGNED, PHASE_RANDOM)
                block = {}
                for scheme in schemes:
                    for phase_mode in phases:
                        c = run_scheme_cell(scenario, distribution, sf, phi,
                                            scheme, phase_mode, seed,
                                            gen_wrapper, audit_generator,
                                            flow_type_name, r142)
                        cells.append(c)
                        block[(scheme, phase_mode)] = c
                        print("seed=%d %s phi=%g scheme=%s phase=%s: 5G=%d "
                              "e2e=%d n_arr=%d (%.0fs)" % (
                                  int(seed), c["scenario"], phi, scheme,
                                  phase_mode, c["gb_total_5g"],
                                  c["e2e_success"][MAIN],
                                  c["n_arrivals_tsn"], c["wall_s"]),
                              flush=True)
                # audit parity across schemes of the same block
                audits = [c["audit"] for c in block.values()]
                for k in ("total", "periodic_total", "event_total"):
                    ref = audits[0][k]
                    for (scheme, phase_mode), c in block.items():
                        if c["audit"][k] != ref:
                            issues.append(
                                "audit parity fail seed=%d %s phi=%g "
                                "scheme=%s phase=%s key=%s" % (
                                    int(seed), scenario + "_" + distribution,
                                    phi, scheme, phase_mode, k))
    # conservation vs same-seed phi0 anchor (per scheme)
    for c in cells:
        if abs(c["phi"]) < 1e-9:
            continue
        anch = next((x for x in cells if x["scenario"] == c["scenario"]
                     and abs(x["phi"]) < 1e-9
                     and x["scheme"] == c["scheme"]
                     and x["seed"] == c["seed"]), None)
        if anch is None:
            issues.append("phi0 anchor missing %s scheme=%s seed=%d" % (
                c["scenario"], c["scheme"], c["seed"]))
            continue
        dev = (c["audit"]["mean_per_sf"] - anch["audit"]["mean_per_sf"]) \
            / anch["audit"]["mean_per_sf"]
        c["budget_dev_vs_phi0"] = float(dev)
    # gb_enhanced identity vs R173 (full sf only, same driver)
    if sf == NUM_SF:
        r173 = json.load(io.open(ROOT / "artifacts/legacy_5g/logs"
                                 / "perturb_static_e2e_gate_multiseed.json",
                                 encoding="utf-8"))
        for c in cells:
            if c["scheme"] != "gb_enhanced":
                continue
            phik = 0.0 if abs(c["phi"]) < 1e-9 else c["phi"]
            ref_col = ("base_slot0" if c["phase_mode"] == PHASE_ALIGNED
                       else "random_base")
            refs = [x for x in r173["cells"]
                    if x["scenario"] == c["scenario"] and abs(x["phi"] - phik)
                    < 1e-9 and x["col"] == ref_col
                    and x["seed"] == c["seed"]]
            if not refs:
                continue
            ref = refs[0]
            ok5 = abs(c["gb_total_5g"] - ref["gb_total_5g"]) < 1e-6
            oke2 = c["e2e_success"][MAIN] == ref["e2e_success"][MAIN]
            c["identity_vs_r173"] = bool(ok5 and oke2)
            if not (ok5 and oke2):
                issues.append("gb identity fail seed=%d %s phi=%g phase=%s "
                              "5G %d!=%d e2e %d!=%d" % (
                                  c["seed"], c["scenario"], c["phi"],
                                  c["phase_mode"], c["gb_total_5g"],
                                  ref["gb_total_5g"],
                                  c["e2e_success"][MAIN],
                                  ref["e2e_success"][MAIN]))
    out = {
        "protocol": {
            "probe": "R178 external access schemes on conserved regime (G6)",
            "sf": sf, "seeds": list(seeds), "generator": "budget_constant (R170)",
            "phis": list(PHI_GRID), "schemes": list(schemes),
            "phases": [PHASE_ALIGNED, PHASE_RANDOM],
            "metric": "gb_total_5g / e2e_success[aos_cqf]",
            "tool": "extensions/legacy_5g/tools/perturb_external_scheme_gate.py",
            "generated": datetime.now().isoformat(timespec="seconds"),
        },
        "cells": cells, "issues": issues,
        "identity_all_pass": not issues,
        "wall_total_s": round(time.time() - t_all, 1),
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_external_scheme_gate.json"
    io.open(out_path, "w", encoding="utf-8").write(
        json.dumps(out, indent=1, default=str))
    print("R178 wrote %s (%d cells, %d issues, wall %.0fs)" % (
        out_path, len(cells), len(issues), out["wall_total_s"]), flush=True)
    for msg in issues:
        print("ISSUE: " + msg, flush=True)
    # concise e2e table per scheme/phase
    for sc_key in ("heavy_beta", "heavy_poisson"):
        print("== %s (e2e aos_cqf, 5-seed means)" % sc_key, flush=True)
        for scheme in SCHEMES:
            row = []
            for phi in PHI_GRID:
                for phase in ((PHASE_ALIGNED,) if abs(phi) < 1e-9
                              else (PHASE_ALIGNED, PHASE_RANDOM)):
                    xs = [c["e2e_success"][MAIN] for c in cells
                          if c["scenario"] == sc_key and c["scheme"] == scheme
                          and abs(c["phi"] - phi) < 1e-9
                          and c["phase_mode"] == phase]
                    if xs:
                        m, h = _ci95(xs)
                        row.append("%g/%s %.0f+-%.0f" % (phi,
                                   phase.split("_")[0][:3], m, h))
            print(" %-12s | %s" % (scheme, " | ".join(row)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
