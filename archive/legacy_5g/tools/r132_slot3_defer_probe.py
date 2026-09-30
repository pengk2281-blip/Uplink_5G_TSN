# -*- coding: utf-8 -*-
"""R132 probe: paper Case-1 slot-3 deferral A/B (read-only, no production change).

Paper literal (L578-584, L596-598): flows generated in slots 0-2 -> CG2/CG3/CG4
of the current subframe; flows generated at the END of the MCG CTUs (slot 3) and
in signaling/guard slots (4-7) are postponed to the NEXT subframe's CG1 (Case 1).

Production code: slot-3 flows are assigned to CG1 and transmitted in the CURRENT
subframe (assign_cg_to_flow returns 0 for slot 3; deferral only triggers for
slot >= mcg_ctu_slots = 4).

Variant A (production): slot 3 -> CG1 immediate.
Variant B (paper Case-1 literal): slot 3 -> deferred_gf_buffer -> next subframe
CG1, wait = T_frame - position (Eq.4 out-of-window branch).
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import contextlib
import io
import sys
import numpy as np

from reproduction.fig67 import make_sim_from_profile, scenario_devices, paper_t_sub
from reproduction.assumptions import PAPER_TARGETS
from reproduction.core import simulation_v4
from reproduction.core import mcg_gf_noma_v3

NUM_SF = int(sys.argv[1]) if len(sys.argv) > 1 else 300
NUM_RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 2


def _install_slot3_defer_patch():
    """Return a patched create_mcg_frameworks that routes slot-3 flows to the
    deferred buffer (paper Case 1) and accounts their wait to next subframe."""
    orig_create = simulation_v4.create_mcg_frameworks

    def patched_create(params, channel_model, frame_structure, sic_decoder):
        frameworks = orig_create(params, channel_model, frame_structure, sic_decoder)
        fw = frameworks.get("gb_enhanced")
        if fw is not None:
            orig_assign = fw._assign_flows_to_cg
            orig_wait = fw._calculate_wait_time

            def assign_slot3_defer(flows, current_subframe, devices=None):
                saved = fw.params.mcg_ctu_slots
                fw.params.mcg_ctu_slots = max(1, saved - 1)  # slot 3 now >= threshold
                try:
                    return orig_assign(flows, current_subframe, devices)
                finally:
                    fw.params.mcg_ctu_slots = saved

            def wait_slot3_defer(flow, current_subframe):
                generation_slot = int(flow.generation_time / fw.params.slot_duration_ms)
                position = generation_slot % fw.params.T_frame
                cg_id = getattr(flow, "assigned_cg", 0)
                # Deferred slot-3 flows (assigned CG1, position = last MCG slot)
                # wait until the next subframe's CG1 window (Eq.4 else-branch).
                if cg_id == 0 and position == fw.params.mcg_ctu_slots - 1:
                    return fw.params.T_frame - position
                return orig_wait(flow, current_subframe)

            fw._assign_flows_to_cg = assign_slot3_defer
            fw._calculate_wait_time = wait_slot3_defer
        return frameworks

    simulation_v4.create_mcg_frameworks = patched_create
    mcg_gf_noma_v3.create_mcg_frameworks = patched_create
    return orig_create


def run_variant(slot3_defer: bool):
    orig_create = None
    if slot3_defer:
        orig_create = _install_slot3_defer_patch()
    results = {}
    try:
        for (dist, scen), spec in PAPER_TARGETS.items():
            np.random.seed(42)
            sim = make_sim_from_profile(
                num_devices=scenario_devices(scen),
                num_subframes=NUM_SF,
                distribution=dist,
                scenario=scen,
                t_sub=paper_t_sub(dist, scen),
                fig67_assumption_profile="paper_public",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                r = sim.run_5g_side_comparison(num_runs=NUM_RUNS)
            gb = np.array(r["gb_enhanced_avg"])
            mcg = np.array(r["mcg_no_gb_avg"])
            overall = (gb.sum() - mcg.sum()) / mcg.sum() * 100 if mcg.sum() > 0 else 0
            lo, hi = r["peak_window"]
            gb_p = gb[lo:hi].mean()
            mcg_p = mcg[lo:hi].mean()
            peak = (gb_p - mcg_p) / mcg_p * 100 if mcg_p > 0 else 0
            results[(dist, scen)] = {"overall": overall, "peak": peak}
    finally:
        if orig_create is not None:
            simulation_v4.create_mcg_frameworks = orig_create
            mcg_gf_noma_v3.create_mcg_frameworks = orig_create
    return results


def norm_l1(results):
    errs = []
    for (dist, scen), v in results.items():
        tgt = PAPER_TARGETS[(dist, scen)]
        if "qualitative" in tgt and tgt.get("qualitative"):
            continue
        errs.append(abs(v[tgt["metric"]] - tgt["target"]))
    return sum(errs) / len(errs) if errs else float("nan")


def main():
    print(f"=== R132 slot-3 defer probe: {NUM_SF}sf x {NUM_RUNS}runs ===")
    a = run_variant(slot3_defer=False)
    b = run_variant(slot3_defer=True)
    print(f"{'scenario':>14} | {'A peak':>7} {'B peak':>7} | {'A over':>7} {'B over':>7} | paper")
    for key in PAPER_TARGETS:
        tgt = PAPER_TARGETS[key]
        print(f"{key[0] + '_' + key[1]:>14} | {a[key]['peak']:7.2f} {b[key]['peak']:7.2f} | "
              f"{a[key]['overall']:7.2f} {b[key]['overall']:7.2f} | {tgt['metric']}={tgt['target']}")
    print(f"NormL1(3q) A={norm_l1(a):.4f}  B={norm_l1(b):.4f}")


if __name__ == "__main__":
    main()
