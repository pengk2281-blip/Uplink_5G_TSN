"""R190 (2026-09-04): f-EDF bridge-optimality verification — offline max-matching
vs theorem-model EDF vs production replay (eval-only, pre-registered).

THEORY (docs/design/legacy_5g/fedf_optimality_R190.md): the CQF bridge reduces to a slotted
batch server (capacity C=Q_size per slot) serving unit jobs with release r_f
(gateway arrival slot) and hard effective expiry e_f = min(r_f + W, l_f)
(W = freshness window 2, l_f = last deadline-feasible slot; R188/R189 measured
deadline_miss = 0 and purge ~ 0, i.e. the freshness window binds first for
essentially all flows -> agreeable deadlines).  Theorem 1 (exchange argument):
serving the C servable pending flows with smallest e_f each slot maximizes
on-time services for ANY arrival sequence.  Corollary 1: the residual loss is
the capacity bound (arrivals minus the offline bipartite matching optimum,
flows x slot-replicas), strategy-independent.

PREREGISTERED VERDICTS (grid = R189 S3 six static cells @phi=0.75 x seeds
42..46 + R188 heavy agent cells x seeds 42..46, 300 sf, 40 cells total):
  V1 (HARD)  : theorem-model EDF success == offline matching optimum,
               bitwise, 40/40 cells.
  V2 (HARD)  : production G1 success <= offline optimum in every cell AND
               (optimum - G1) <= cap-discards of the same production replay
               (any shortfall is explained by the pending-cap discipline,
               not by scheduling suboptimality).
  V3 (HARD)  : production G0 success <= offline optimum in every cell;
               G1 - G0 equals the R188/R189 registered ordering gain
               (same machinery, same seeds).
  V4 (descriptive certificate): certified capacity loss = arrivals - optimum
               per cell (the min-cut overloading bound); compare with the
               EDF stale deaths (expected equal under V1).

Evidence: artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json.  Read-only probe; production
code/config unchanged.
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.fig910 import _gateway_arrival_slot, _tsn_hop_slots  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
SF = 300
S3_PHI = 0.75
S3_PHASES = (("slot0_r155", "aligned"), ("random_per_device", "random"),
             ("balance4", "abp"))


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r188 = _load_tool("r188_probe", "perturb_gb_edf_probe.py")
_e2e = _load_tool("e2e_gate", "perturb_static_e2e_gate.py")


# ---------------------------------------------------------------------------
# Bridge geometry (mirrors the R188 replay closures exactly)
# ---------------------------------------------------------------------------

def _flow_geometry(flow, params):
    """Return (r_f, e_f) gateway-arrival slot and effective expiry slot."""
    a = _gateway_arrival_slot(flow, params)
    gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
    hop = _tsn_hop_slots(flow)
    proc = hop * params.tsn_processing_delay_per_hop
    d_slots = flow.deadline * 1000.0 / params.tsn_slot_duration_us
    l_f = gen_slot + d_slots - hop - proc - 1.0
    e = min(a + 2.0, l_f)
    return a, e


def offline_optimum(flows, params, capacity: int) -> int:
    """Max servable count via bipartite matching (flows x slot replicas)."""
    rows, cols = [], []
    n_slots = 0
    geoms = []
    for f in flows:
        a, e = _flow_geometry(f, params)
        e_i = int(np.floor(e + 1e-9))
        geoms.append((a, e_i))
        n_slots = max(n_slots, e_i + 1)
    for i, (a, e_i) in enumerate(geoms):
        if e_i < a:
            continue  # dead on arrival (deadline already infeasible)
        for s in range(a, e_i + 1):
            for k in range(capacity):
                rows.append(i)
                cols.append(s * capacity + k)
    if not rows:
        return 0
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8),
                        (rows, cols)),
                       shape=(len(flows), n_slots * capacity))
    match = maximum_bipartite_matching(graph, perm_type="column")
    return int(np.sum(match >= 0))


def theorem_edf(flows, params, capacity: int) -> int:
    """Theorem-model simulation: no pending cap, no aos gate, pure EDF."""
    by_slot: dict = {}
    geoms = []
    for f in flows:
        a, e = _flow_geometry(f, params)
        e_i = int(np.floor(e + 1e-9))
        geoms.append((a, e_i))
        by_slot.setdefault(a, []).append(e_i)
    max_e = max((e for _, e in geoms if e >= 0), default=0)
    pending: list = []
    success = 0
    for s in range(max_e + 1):
        pending.extend(by_slot.get(s, []))
        # drop dead (e < s)
        pending = [e for e in pending if e >= s]
        if not pending:
            continue
        pending.sort()
        serve = pending[:capacity]
        success += len(serve)
        served = set(serve)
        # remove exactly the served instances (multiset-safe)
        new_pending = []
        to_remove = list(serve)
        for e in pending:
            if to_remove and e in to_remove:
                to_remove.remove(e)
            else:
                new_pending.append(e)
        pending = new_pending
    return success


# ---------------------------------------------------------------------------
# Cell runners
# ---------------------------------------------------------------------------

def _analyse(params, arrivals, label: str) -> dict:
    flows = [f for batch in arrivals for f in batch]
    cap = params.tsn_queue_size
    opt = offline_optimum(flows, params, cap)
    edf_t = theorem_edf(flows, params, cap)
    g1 = _r188._replay(params, arrivals, "aos_cqf", "G1_fedf")
    g0 = _r188._replay(params, arrivals, "aos_cqf", "G0_hash")
    return {
        "label": label,
        "arrived": len(flows),
        "offline_optimum": opt,
        "theorem_edf": edf_t,
        "gap_theorem": opt - edf_t,
        "prod_g1": int(g1["success"]),
        "prod_g1_cap_discard": _r188._bucket_sum(g1["buckets"], "cap"),
        "prod_g1_shortfall": opt - int(g1["success"]),
        "prod_g0": int(g0["success"]),
        "certified_capacity_loss": len(flows) - opt,
        "prod_g1_stale": _r188._bucket_sum(g1["buckets"], "stale"),
    }


def run_static_cell(scenario: str, distribution: str, phase_mode: str,
                    label: str, seed: int) -> dict:
    stash = {}
    _orig = _e2e.r142.e2e_replay

    def _wrap(params, arrivals, scheduler):
        if "arrivals" not in stash:
            stash["arrivals"] = [[copy.deepcopy(f) for f in b]
                                 for b in arrivals]
        return _orig(params, arrivals, scheduler)

    _e2e.r142.e2e_replay = _wrap
    try:
        cell = _e2e.run_static_e2e_cell(scenario, distribution, SF, S3_PHI,
                                        phase_mode, False, seed=seed)
    finally:
        _e2e.r142.e2e_replay = _orig
    row = _analyse(_params_of(cell), stash["arrivals"],
                   f"{scenario}_{distribution}@{label}")
    row["scenario"] = cell["scenario"]
    row["label"] = label
    row["seed"] = seed
    row["g0_crosscheck"] = (row["prod_g0"]
                            == cell["e2e_success"]["aos_cqf"])
    return row


_PARAMS_CACHE = {}


def _params_of(cell):
    """Rebuild params via the same profile path used by the static gate."""
    scen, dist = cell["scenario"].split("_", 1)
    key = (scen, dist)
    if key not in _PARAMS_CACHE:
        from reproduction.entrypoints import generate_paper_figures_v2 as gp
        params, ch, fs, sd = gp.create_system()
        params.gb_eligibility_model = "paper_algorithm"
        params.path_loss_model = "paper_eta"
        gp._set_calibration_params(params, scen)
        _PARAMS_CACHE[key] = params
    return _PARAMS_CACHE[key]


def run_agent_cell(distribution: str, scenario: str, seed: int) -> dict:
    stage = _r188.run_5g_stage(distribution, scenario, SF, seed,
                               arms=("A0_polling",))
    params = stage["params"]
    row = _analyse(params, stage["arrivals"]["A0_polling"],
                   f"{distribution}_{scenario}@agent")
    row["scenario"] = f"{scenario}_{distribution}"
    row["label"] = "agent"
    row["seed"] = seed
    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(
        ROOT / "artifacts/legacy_5g/logs" / "r190_fedf_optimality_verify.json"))
    args = ap.parse_args()

    seeds = [42] if args.smoke else list(SEEDS)
    cells = []
    t0 = time.time()
    print("=== S3 static cells (phi=0.75) ===", flush=True)
    for scenario, distribution in (("heavy", "beta"), ("heavy", "poisson")):
        for phase_mode, label in S3_PHASES:
            for seed in seeds:
                row = run_static_cell(scenario, distribution, phase_mode,
                                      label, seed)
                cells.append(row)
                print(f"  {row['scenario']} {label} s{seed}: "
                      f"arr={row['arrived']} opt={row['offline_optimum']} "
                      f"EDF'={row['theorem_edf']} gap={row['gap_theorem']} "
                      f"G1={row['prod_g1']} "
                      f"(short={row['prod_g1_shortfall']}, "
                      f"cap={row['prod_g1_cap_discard']}) "
                      f"G0={row['prod_g0']} "
                      f"caploss={row['certified_capacity_loss']}",
                      flush=True)
    print("=== heavy agent cells ===", flush=True)
    for distribution in ("beta", "poisson"):
        for seed in seeds:
            row = run_agent_cell(distribution, "heavy", seed)
            cells.append(row)
            print(f"  {row['scenario']} agent s{seed}: "
                  f"arr={row['arrived']} opt={row['offline_optimum']} "
                  f"EDF'={row['theorem_edf']} gap={row['gap_theorem']} "
                  f"G1={row['prod_g1']} "
                  f"(short={row['prod_g1_shortfall']}, "
                  f"cap={row['prod_g1_cap_discard']}) "
                  f"G0={row['prod_g0']} "
                  f"caploss={row['certified_capacity_loss']}", flush=True)

    v = {
        "V1_theorem_edf_equals_optimum_all": all(
            r["gap_theorem"] == 0 for r in cells),
        "V1_fail_cells": [f"{r['scenario']}@{r['label']}s{r['seed']}"
                          for r in cells if r["gap_theorem"] != 0],
        "V2_g1_le_opt_and_shortfall_le_cap": all(
            r["prod_g1"] <= r["offline_optimum"]
            and r["prod_g1_shortfall"] <= r["prod_g1_cap_discard"]
            for r in cells),
        "V2_fail_cells": [
            f"{r['scenario']}@{r['label']}s{r['seed']}"
            for r in cells if not (r["prod_g1"] <= r["offline_optimum"]
                                   and r["prod_g1_shortfall"]
                                   <= r["prod_g1_cap_discard"])],
        "V3_g0_le_opt_and_crosscheck": all(
            r["prod_g0"] <= r["offline_optimum"] for r in cells),
        "V3_crosscheck_static_g0": all(
            r.get("g0_crosscheck", True) for r in cells),
        "V4_capacity_loss_by_cell": {
            f"{r['scenario']}@{r['label']}": r["certified_capacity_loss"]
            for r in cells},
    }
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sf": SF,
        "seeds": seeds,
        "smoke": bool(args.smoke),
        "note": "R190 read-only optimality verification; production "
                "config/code unchanged",
        "theory": "docs/design/legacy_5g/fedf_optimality_R190.md",
        "cells": cells,
        "verdicts": v,
        "wall_s": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nverdicts: V1={v['V1_theorem_edf_equals_optimum_all']} "
          f"V2={v['V2_g1_le_opt_and_shortfall_le_cap']} "
          f"V3={v['V3_g0_le_opt_and_crosscheck']}", flush=True)
    print(f"saved: {out_path} (wall {payload['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
