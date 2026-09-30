"""R187b gateway freshness-window utilization probe (pre-registered).

Context (honest reframe after R187 smoke): in the production decode-limited
regime the gateway is UNDERLOADED (only decoded flows arrive; inflow <
capacity), per-flow waits are trivially <= 2 slots, and the aligned collapse
lives at the 5G GF contention layer (F1/L) — the sub-capacity W2 bound of
docs/design/legacy_5g/wctt_bound_derivation_R187.md holds but never binds.  The regime where
the GATEWAY binds is the dedicated-grant ceiling (R179 det_hi): every
periodic flow is delivered error-free, so gateway inflow ~= offered load
(~50/sf) >> capacity (C=3/slot = 24/sf), and the per-slot CQF freshness
discipline (_is_stale_by_deadline: gateway wait > 2 slots => stale, F=2)
becomes the active constraint.

PRE-REGISTERED LAW (freshness-window utilization):
  Under freshness F (slots) and capacity C (flows/slot), a subframe whose
  fresh-arriving slots number A can inject at most A*C flows per subframe —
  flows waiting beyond F slots are discarded regardless of capacity.
    - Aligned profile (all arrivals in <= F+1 slots): injection cap
      (F+1)*C = 9/sf = 37.5% of the 24/sf capacity.
    - Balanced profile (arrivals spread over T_frame slots with per-slot
      count >= C): injection approaches T_frame*C = 24/sf (full capacity),
      bounded by inflow and 5G-side deadline margins.
  This gives the MECHANISM for R179's B1-2 observation (aligned dedicated
  grants underperform balanced at e2e): alignment starves the freshness
  window, wasting gateway capacity, NOT queueing delay per se.

PRE-REGISTERED VERDICTS (cells: heavy_{beta,poisson} x phi {0.75, 1.0} x
mode {det_hi_align, det_hi_bal} x seeds 42..46, 300 sf, R179 machinery):
  V-U1 (aligned cap):  det_hi_align injected/sf <= (F+1)*C + 1 = 10
      at every phi>=0.75 cell.
  V-U2 (balance restores): paired det_hi_bal - det_hi_align injected/sf
      >= +6 (i.e., >= 2/3 of the aligned cap again) at every cell, CI
      over 5 seeds excludes 0.
  V-U3 (freshness discipline): injected flows' max wait W <= F+1 = 3
      in BOTH modes (the stale rule enforces it by construction — a
      consistency check, not a discovery).
  V-U4 (identity): the instrumented replay's deadline-met count equals
      the official r142.e2e_replay "cqf" value of the same cell
      (bit-exact; validates the replay engine on det-cell flows).
  V-U5 (utilization): aligned utilization (injected/sf / 24) <= 0.45;
      balanced >= 0.55 at phi=1.0.

Method: run R179 run_det_cell with a shim r142 module whose e2e_replay
captures (params, arrivals) on the first (cqf) call, then replay the
gateway with the R143-validated instrumented engine extended with
stale/cap discard counters and the deadline success check.

Evidence: artifacts/legacy_5g/logs/perturb_gateway_utilization_probe.json.  Read-only.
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
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))

from reproduction.fig910 import (  # noqa: E402
    _gateway_arrival_slot,
    _is_stale_by_deadline,
    _select_batch_unbiased,
    _tsn_hop_slots,
)

T95 = {4: 2.776}
SEEDS = (42, 43, 44, 45, 46)
NUM_SF = 300
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
PHIS = (0.75, 1.0)
MODES = ("det_hi_align", "det_hi_bal")
F_FRESH = 2
C_SLOT = 3


def _load_tool(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, tool_path(filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def replay_gateway(params, arrivals):
    """R143-validated carry_gateway_pending engine + discard/success counters."""
    gateway_capacity = params.tsn_queue_size  # multiplier = 1
    slot_ms = params.slot_duration_ms
    proc = params.tsn_processing_delay_per_hop
    slot_us = params.tsn_slot_duration_us

    arrivals_by_slot = {}
    max_arrival_slot = 0
    for batch in arrivals:
        for flow in batch:
            ga = _gateway_arrival_slot(flow, params)
            arrivals_by_slot.setdefault(ga, []).append(flow)
            max_arrival_slot = max(max_arrival_slot, ga)

    pending = []
    waits = []
    stale_disc = 0
    cap_disc = 0
    success = 0
    injected_per_slot = {}
    max_deadline_slots = max(
        (int(np.ceil(f.deadline / slot_ms)) for b in arrivals for f in b),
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
            cap_disc += len(pending) - cap
            pending = pending[:cap]
        if not pending:
            continue
        fresh = [f for f in pending
                 if not _is_stale_by_deadline(f, slot, params)]
        stale_disc += len(pending) - len(fresh)
        pending = fresh
        if not pending:
            continue
        batch_sel = _select_batch_unbiased(pending, gateway_capacity, slot)
        if not batch_sel:
            continue
        sel_ids = {f.flow_id for f in batch_sel}
        pending = [f for f in pending if f.flow_id not in sel_ids]
        injected_per_slot[slot] = len(batch_sel)
        for f in batch_sel:
            ga = _gateway_arrival_slot(f, params)
            waits.append(slot - ga)
            gen = int(round(f.generation_time / slot_ms))
            hop = _tsn_hop_slots(f)
            lat_ms = (slot - gen + hop + hop * proc + 1) * slot_us / 1000.0
            if lat_ms <= f.deadline:
                success += 1
    return {
        "n_arrivals": sum(len(b) for b in arrivals),
        "n_injected": len(waits),
        "n_success": success,
        "stale_discarded": stale_disc,
        "cap_discarded": cap_disc,
        "W_max": int(max(waits)) if waits else 0,
        "W_p99": float(np.percentile(waits, 99)) if waits else 0.0,
    }


class R142Shim:
    """Captures (params, arrivals) on the first e2e_replay call per cell.

    All other attribute access delegates to the real r142 module
    (_tsn_hop_slots, flow_type_name, ...).
    """
    def __init__(self, real):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "captured", None)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def e2e_replay(self, params, arrivals, scheduler):
        if self.captured is None:
            object.__setattr__(self, "captured", (params, arrivals))
        return self._real.e2e_replay(params, arrivals, scheduler)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 40 if args.smoke else args.sf
    seeds = (42,) if args.smoke else SEEDS
    phis = (0.75,) if args.smoke else PHIS

    r179 = _load_tool("r179_mod_b", "perturb_dedicated_grant_gate.py")
    r170 = _load_tool("perturb_load_phase_control_b",
                      "perturb_load_phase_control.py")
    r142real = _load_tool("r142_probe_b", "r142_fig8_e2e_decomposition.py")
    gen_wrapper = r170.LoadPhaseFlowGenerator
    audit_generator = r170.audit_generator

    out = {
        "protocol": {
            "probe": "R187b gateway freshness-window utilization",
            "sf": sf, "seeds": list(seeds),
            "modes": list(MODES), "phis": list(phis),
            "F_fresh": F_FRESH, "C_slot": C_SLOT,
            "cap_per_sf": 24,
            "law": "(F+1)*C aligned cap = 9/sf; balanced -> up to 24/sf",
        },
        "cells": [],
        "verdicts": {},
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    t0 = time.time()
    issues = []
    paired = {}
    for seed in seeds:
        for scenario, distribution in SCENARIOS:
            for phi in phis:
                for mode in MODES:
                    shim = R142Shim(r142real)
                    cell = r179.run_det_cell(
                        scenario, distribution, sf, phi, mode, seed,
                        gen_wrapper, audit_generator,
                        r142real.flow_type_name, shim)
                    params, arrivals = shim.captured
                    rep = replay_gateway(params, arrivals)
                    rec = {
                        "scenario": cell["scenario"],
                        "phi": phi, "mode": mode, "seed": seed,
                        "official_e2e_cqf": cell["e2e_success"]["cqf"],
                        "replay_n_success": rep["n_success"],
                        "identity": rep["n_success"]
                        == cell["e2e_success"]["cqf"],
                        "injected_per_sf": rep["n_injected"] / sf,
                        "utilization": rep["n_injected"] / sf / 24.0,
                        **rep,
                    }
                    out["cells"].append(rec)
                    paired.setdefault((cell["scenario"], phi, seed), {})[mode] = rec
                    if not rec["identity"]:
                        issues.append(
                            f"identity {cell['scenario']} phi={phi:g} "
                            f"seed={seed} {mode}: replay "
                            f"{rep['n_success']} vs official "
                            f"{cell['e2e_success']['cqf']}")
                    print(f"{cell['scenario']} phi={phi:g} {mode} s{seed}: "
                          f"arr={rep['n_arrivals']} inj={rep['n_injected']} "
                          f"({rec['injected_per_sf']:.1f}/sf, "
                          f"u={rec['utilization']:.2f}) stale="
                          f"{rep['stale_discarded']} Wmax={rep['W_max']} "
                          f"succ={rep['n_success']} "
                          f"[{time.time()-t0:.0f}s]", flush=True)

    # verdicts
    al = [c for c in out["cells"] if c["mode"] == "det_hi_align"]
    bal = [c for c in out["cells"] if c["mode"] == "det_hi_bal"]
    v_u1 = all(c["injected_per_sf"] <= (F_FRESH + 1) * C_SLOT + 1
               for c in al)
    diffs = []
    for key, d in paired.items():
        if "det_hi_align" in d and "det_hi_bal" in d:
            diffs.append(d["det_hi_bal"]["injected_per_sf"]
                         - d["det_hi_align"]["injected_per_sf"])
    m = mean(diffs) if diffs else 0.0
    s = stdev(diffs) if len(diffs) > 1 else 0.0
    ci = T95[4] * s / 5 ** 0.5 if len(diffs) >= 5 else None
    v_u2 = bool(diffs) and all(x >= 6.0 for x in diffs)
    v_u3 = all(c["W_max"] <= F_FRESH + 1 for c in out["cells"])
    v_u4 = all(c["identity"] for c in out["cells"])
    bal10 = [c for c in bal if c["phi"] == 1.0]
    v_u5 = (all(c["utilization"] <= 0.45 for c in al)
            and bool(bal10)
            and all(c["utilization"] >= 0.55 for c in bal10))
    out["verdicts"] = {
        "V-U1_aligned_cap_9psf": v_u1,
        "V-U2_balance_restores_ge6": {
            "pass": v_u2, "mean_diff_per_sf": m, "ci95": ci,
            "min_diff": min(diffs) if diffs else None,
        },
        "V-U3_freshness_wait_le3": v_u3,
        "V-U4_identity_replay_vs_official": v_u4,
        "V-U5_utilization_contrast": v_u5,
    }
    out["issues"] = issues
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_gateway_utilization_probe.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["verdicts"], indent=1))
    print(f"evidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
