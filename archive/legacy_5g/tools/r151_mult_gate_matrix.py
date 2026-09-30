"""R151 probe: can ANY (multiplier x gate-timing) combination restore the
paper's Fig.8 AoS gap (+0.7-1.2%) under CURRENT code?

Historical chain this probe closes:
- V7.0 (2026-06-06, README): finite gateway injection introduced; with
  gateway_capacity_multiplier=2 the gap was +0.26-0.78% (light) —
  "matches paper's slightly-above". Three unfaithful mechanisms were
  rejected then (fixed AoS slot saving / single-gateway Q_size=3 /
  priority reorder).
- July fixes (M8 / HIGH-C / Round 9/15/16/18): gate formula made
  paper-literal (Eq.2/Eq.13 at ARRIVAL time), selection unbiased.
- R67 (2026-08-05): multiplier 2/4 -> 1 (paper-literal Q_size), with a
  side observation "AoS == CQF preserved in all 12 (combo x multiplier)
  cases" — measured on AUGUST code (pre-R114/R148).
- R149/R150 (2026-09-01): current code, multiplier=1: discard set empty,
  injection-time semantics gives only +0.02%.

This probe re-measures the full matrix on CURRENT production code:
multiplier in {1, 2, 4} x gate mode in {cqf, arrival, injection} on the
real Fig.8 5G-stage arrivals (all four scenarios). The
multiplier=2 x injection cell approximates the V7.0-era configuration
(pre-July gate formula double-counted wait, closest to injection-time).

Read-only probe: no production code modified.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))

from r67_e2e_transmission_diagnosis import run_5g_stage  # noqa: E402
from reproduction.fig910 import (  # noqa: E402
    _gateway_arrival_slot,
    _is_stale_by_deadline,
    _select_batch_unbiased,
    _tsn_hop_slots,
)
from reproduction.core.simulation_v4 import paper_aos_gate_allows  # noqa: E402

MULTIPLIERS = (1, 2, 4)
MODES = ("cqf", "arrival", "injection")
COMBOS = [
    ("poisson", "heavy", 300),
    ("beta", "heavy", 600),
    ("poisson", "light", 300),
    ("beta", "light", 300),
]


def replay(params, arrivals, mode: str, multiplier: int) -> Counter:
    """Faithful copy of the production carry_gateway_pending branch with
    parameterized gateway capacity multiplier and gate timing (r143 engine)."""
    is_aos = mode in ("arrival", "injection")
    gateway_capacity = params.tsn_queue_size * multiplier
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
    max_deadline_slots = max(
        (int(np.ceil(f.deadline / slot_ms)) for b in arrivals for f in b),
        default=params.T_frame,
    )
    c = Counter()
    for slot in range(max_arrival_slot + max_deadline_slots + 1):
        new = arrivals_by_slot.get(slot, [])
        if new:
            pending.extend(sorted(new, key=lambda f: f.flow_id))
            c["arrived"] += len(new)
        if not pending:
            continue
        cap = gateway_capacity * params.T_frame
        if len(pending) > cap:
            pending = pending[:cap]
        if not pending:
            continue
        fresh = [f for f in pending if not _is_stale_by_deadline(f, slot, params)]
        pending = fresh
        if not pending:
            continue
        if is_aos:
            if mode == "arrival":
                ok = [f for f in pending
                      if paper_aos_gate_allows(
                          params, f, _gateway_arrival_slot(f, params))]
            else:
                ok = [f for f in pending
                      if paper_aos_gate_allows(params, f, slot)]
            c["gate_discard"] += len(pending) - len(ok)
            pool = ok
            pending = ok
        else:
            pool = pending
        batch_sel = _select_batch_unbiased(pool, gateway_capacity, slot)
        if not batch_sel:
            continue
        sel_ids = {f.flow_id for f in batch_sel}
        pending = [f for f in pending if f.flow_id not in sel_ids]
        c["injected"] += len(batch_sel)
        for f in batch_sel:
            gen = int(round(f.generation_time / slot_ms))
            hop = _tsn_hop_slots(f)
            lat_ms = (slot - gen + hop + hop * proc + 1) * slot_us / 1000.0
            if lat_ms <= f.deadline:
                c["success"] += 1
    return c


def main() -> int:
    log = {}
    for distribution, scenario, sf in COMBOS:
        key = f"{scenario}_{distribution}"
        print(f"===== {key} ({sf}sf) =====", flush=True)
        t0 = time.time()
        stage = run_5g_stage(distribution, scenario, sf, "calibration", "artifacts/legacy_5g/models")
        params = stage["params"]
        log[key] = {}
        for fw in ("mcg_no_gb", "gb_enhanced"):
            log[key][fw] = {}
            for mult in MULTIPLIERS:
                succ = {}
                for mode in MODES:
                    arr = [[copy.deepcopy(f) for f in b]
                           for b in stage["arrivals"][fw]]
                    succ[mode] = replay(params, arr, mode, mult)["success"]
                base = succ["cqf"]
                row = {
                    "cqf": base,
                    "gap_arrival_pct": 100 * (succ["arrival"] / base - 1),
                    "gap_injection_pct": 100 * (succ["injection"] / base - 1),
                }
                log[key][fw][f"mult{mult}"] = row
                print(f"  {fw} mult={mult}: cqf {base} | "
                      f"arrival {succ['arrival']} ({row['gap_arrival_pct']:+.3f}%) | "
                      f"injection {succ['injection']} ({row['gap_injection_pct']:+.3f}%)",
                      flush=True)
        print(f"  [stage {time.time()-t0:.0f}s]", flush=True)
    out = ROOT / "artifacts/legacy_5g/logs" / "r151_mult_gate_matrix.json"
    out.write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"\nevidence -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
