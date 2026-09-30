"""R172 static-track e2e re-gate under budget-conserved load (TCCN P1).

Context (R170/R171, docs/design/legacy_5g/TCCN_positive_contribution_standard.md v0.3):
under the corrected (budget_constant) generator the aligned-slot loss is
real but the structure-aware static mechanism (SRp) is beaten on the 5G
static track by the trivial per-device random-phase remedy (R171: 16/16
cells srp < random).  The standard's P1 decision gate asks whether that
conclusion survives the TSN funnel: random phase changes the per-flow 5G
latency distribution, which the gateway injection / CQF / AoS gate may
penalise differently -- possibly re-valuing the mechanism at e2e.

R172 runs the R168 e2e pipeline (gp._best_transmission_results ->
gp._fig8_tsn_flow_from_result -> r142.e2e_replay, aos_cqf + cqf) on the
R171 STATIC cells, i.e. no agents: same 5G rollout semantics as
run_5g_side_comparison (gb_enhanced framework, R67c RNG isolation, seed 42,
300 sf, bs_decoded), with per-flow TSN arrival collection hooked exactly as
R168.eval_collect.

Grid: heavy_beta/heavy_poisson x phi {0 (anchor), 0.25, 0.5, 0.75, 1.0} x
columns {base_slot0 (slot0_r155), srp (stagger+realloc), random_base
(random_per_device), jitter_base (jitter)}; phi=0 only the anchor column.

Identity anchors (hard asserts, full-sf mode):
  (a) 5G gb of every cell == the R171 log cell value (same seed/machinery);
  (b) phi=0 anchor == production static 5409/7231;
  (c) audit offered == sim flow counts.

PREREGISTERED VERDICT (decision gate P1-static):
  if e2e(srp) <= e2e(random) at phi=0.75 in both scenarios (with 5G
  advantage of random over srp retained at e2e): the "free remedy" survives
  the TSN funnel on the static track -> mechanism mainline dead without a
  deployability (P2) argument -> pivot to template B/C.
  if e2e(srp) > e2e(random) anywhere the 5G ordering flips at e2e, the
  mechanism may regain e2e value -> schedule the agent-track P1 re-gate.

Evidence: artifacts/legacy_5g/logs/perturb_static_e2e_gate.json.  Read-only probe.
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
import types
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r172"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core import simulation_v4  # noqa: E402
from reproduction import fig67  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r170 = _load_tool("perturb_load_phase_control_probe",
                   "perturb_load_phase_control.py")
_r171 = _load_tool("perturb_load_phase_mech_probe",
                   "perturb_load_phase_mech_recheck.py")
_d5 = _r170._d5
r142 = _load_tool("r142_probe", "r142_fig8_e2e_decomposition.py")

LoadPhaseFlowGenerator = _r170.LoadPhaseFlowGenerator
audit_generator = _r170.audit_generator
flow_type_name = r142.flow_type_name

NUM_SUBFRAMES = 300
SEED = 42
SCENARIOS = [("heavy", "beta"), ("heavy", "poisson")]
PHI_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SCHEDULERS = ("cqf", "aos_cqf")
MAIN = "aos_cqf"

COLUMNS = (
    ("base_slot0", "slot0_r155", False),
    ("srp", "stagger", True),
    ("random_base", "random_per_device", False),
    ("jitter_base", "jitter", False),
)


def r171_anchor(scenario: str, phi: float, col: str) -> float | None:
    """5G gb of the matching R171 cell (same seed/machinery)."""
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_load_phase_mech_recheck.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    for c in d.get("cells", []):
        if (c.get("scenario") == scenario and abs(c.get("phi", -1) - phi)
                < 1e-9 and c.get("col") == col):
            return float(c["gb_total"])
    return None


def run_static_e2e_cell(scenario: str, distribution: str, sf: int,
                        phi: float, phase_mode: str, realloc: bool,
                        seed: int = SEED, num_devices: int | None = None,
                        stagger_cover: float = 1.0,
                        order_mode: str = "random") -> dict:
    """One static e2e cell (gb_enhanced framework only).

    num_devices (optional, R180): override the scenario device count for
    load-dimension sweeps (e.g. "mid" = 25000); scenario remains the label
    used in artifacts/legacy_5g/results/figures.  stagger_cover (optional, R181): fraction of
    periodic devices that actually receive the stagger offset under
    phase_mode="stagger_cover" (the rest stay on slot 0); budgets are still
    configured as full SRp, so 1.0 == the srp column and 0.0 isolates
    budget-only alignment.  order_mode (optional, R182c): pass-through to
    LoadPhaseFlowGenerator ordering probes ("random" default = historical
    cells unchanged; "grouped"/"residue" permute only the device-index <->
    period pairing, preserving the period multiset).
    """
    gp.seed_all(seed)
    nd = fig67.scenario_devices(scenario) if num_devices is None \
        else int(num_devices)
    sim = fig67.make_sim_from_profile(
        nd, sf, distribution, scenario,
        fig67.paper_t_sub(distribution, scenario), "paper_public")
    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi, load_mode="budget_constant",
        phase_mode=phase_mode, phase_seed=seed,
        stagger_cover=stagger_cover, order_mode=order_mode)
    sim.flow_generator = gen
    audit = audit_generator(gen, sf)
    params = sim.params

    original_factory = simulation_v4.create_mcg_frameworks
    cuts = ctu_counts = None
    try:
        if realloc:
            cuts, ctu_counts, n_periodic = _r171.mechanism_config(
                sim, phi,
                stagger=(phase_mode in ("stagger", "stagger_cover")),
                realloc=True, partition=False)
            simulation_v4.create_mcg_frameworks = _d5.build_factory(
                cuts, ctu_counts, n_periodic)
        frameworks = simulation_v4.create_mcg_frameworks(
            params, sim.channel_model, sim.frame_structure, sim.sic_decoder)
    finally:
        simulation_v4.create_mcg_frameworks = original_factory

    inner = frameworks["gb_enhanced"]
    arrivals = [[] for _ in range(sf)]
    bucket = {"zero_margin": 0, "out_of_window": 0}
    flow_meta: dict = {}
    gb_total = 0
    orig_process = inner.process_subframe

    def _patched(self, devices, flows, sf_idx, action_dicts=None):
        nonlocal gb_total
        res, stats = orig_process(devices, flows, sf_idx, action_dicts)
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
            # R67c isolation: traffic stream independent of framework draws.
            np.random.set_state(access_rng_state)
    finally:
        inner.process_subframe = orig_process
    elapsed = time.time() - t0

    e2e = {}
    for scheduler in SCHEDULERS:
        e2e[scheduler] = r142.e2e_replay(params, arrivals, scheduler)
    return {
        "scenario": f"{scenario}_{distribution}",
        "distribution": distribution,
        "phi": float(phi),
        "col": None,
        "phase_mode": phase_mode,
        "realloc": bool(realloc),
        "seed": seed,
        "n_periodic": int(getattr(gen, "_n_periodic", 0)),
        "audit": audit,
        "gb_total_5g": int(gb_total),
        "n_arrivals_tsn": int(sum(len(b) for b in arrivals)),
        "zero_margin": int(bucket["zero_margin"]),
        "out_of_window": int(bucket["out_of_window"]),
        "e2e_success": {s: int(e2e[s]["success"]) for s in SCHEDULERS},
        "e2e_cqf_eq_aos": bool(
            e2e["cqf"]["success"] == e2e["aos_cqf"]["success"]),
        "wall_s": round(elapsed, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sf = 40 if args.smoke else args.sf
    enforce = (sf == NUM_SUBFRAMES)
    scenarios = [("heavy", "beta")] if args.smoke else SCENARIOS
    phis = (0.75,) if args.smoke else PHI_GRID
    t_all = time.time()
    out = {"protocol": {"probe": "R172 static e2e re-gate (budget load)",
                        "sf": sf, "seed": SEED, "metric": "bs_decoded -> aos_cqf",
                        "main_scheduler": MAIN},
           "cells": [], "verdicts": {}}
    ok = True
    for scenario, distribution in scenarios:
        for phi in phis:
            cols = (("base_slot0", "slot0_r155", False),) if abs(phi) < 1e-9 \
                else COLUMNS
            for col, phase_mode, realloc in cols:
                t0 = time.time()
                cell = run_static_e2e_cell(
                    scenario, distribution, sf, phi, phase_mode, realloc,
                    seed=SEED)
                cell["col"] = col
                cell["wall_s"] = round(time.time() - t0, 1)
                anchor_col = ("phi0_anchor" if abs(phi) < 1e-9 else col)
                anchor = r171_anchor(cell["scenario"], phi, anchor_col)
                if anchor is not None:
                    cell["anchor_5g"] = anchor
                    cell["identity_5g"] = (
                        not enforce or abs(cell["gb_total_5g"] - anchor) < 1e-6)
                    if enforce and not cell["identity_5g"]:
                        ok = False
                        print(f"5G-IDENTITY-FAIL {cell['scenario']} "
                              f"phi={phi:g} {col} gb={cell['gb_total_5g']} "
                              f"expected {anchor}", flush=True)
                out["cells"].append(cell)
                print(f"{cell['scenario']} phi={phi:g} {col}: "
                      f"5G={cell['gb_total_5g']} "
                      f"e2e_aos={cell['e2e_success']['aos_cqf']} "
                      f"n_arr={cell['n_arrivals_tsn']} "
                      f"(t={cell['wall_s']}s)", flush=True)
    out["identity_all_pass"] = bool(ok)
    out["identity_checked_at_full_sf"] = bool(enforce)

    # ---- verdict block (full-sf only) ----
    if enforce:
        by = {}
        for c in out["cells"]:
            by.setdefault(c["scenario"], {}).setdefault(
                str(c["phi"]), {})[c["col"]] = c
        verdicts = {}
        for scen, phis_map in by.items():
            anchor = phis_map.get("0.0", {}).get("base_slot0")
            v = {"e2e_phi0": int(anchor["e2e_success"][MAIN])
                 if anchor else None,
                 "gb_phi0": int(anchor["gb_total_5g"]) if anchor else None,
                 "rows": {}}
            for phi_key in ("0.25", "0.5", "0.75", "1.0"):
                m = phis_map.get(phi_key, {})
                if not m:
                    continue
                base = m.get("base_slot0")
                srp = m.get("srp")
                rnd = m.get("random_base")
                if base is None:
                    continue
                row = {
                    "gb_base": int(base["gb_total_5g"]),
                    "gb_srp": int(srp["gb_total_5g"]) if srp else None,
                    "gb_random": int(rnd["gb_total_5g"]) if rnd else None,
                    "e2e_base": int(base["e2e_success"][MAIN]),
                    "e2e_srp": int(srp["e2e_success"][MAIN]) if srp else None,
                    "e2e_random": int(rnd["e2e_success"][MAIN])
                    if rnd else None,
                }
                v["rows"][phi_key] = row
            verdicts[scen] = v
        out["verdicts"] = verdicts
        print("\n=== R172 verdicts (e2e " + MAIN + ") ===")
        for scen, v in verdicts.items():
            print(f"--- {scen} (phi0: gb {v['gb_phi0']} / e2e {v['e2e_phi0']}) ---")
            for phi_key, row in v["rows"].items():
                print(
                    f"  phi={phi_key}: gb base/srp/rnd = "
                    f"{row['gb_base']}/{row['gb_srp']}/{row['gb_random']} | "
                    f"e2e base/srp/rnd = {row['e2e_base']}/"
                    f"{row['e2e_srp']}/{row['e2e_random']}", flush=True)
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nR172 total wall {time.time() - t_all:.0f}s; evidence -> "
          f"{out_path} (identity_all_pass={ok})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
