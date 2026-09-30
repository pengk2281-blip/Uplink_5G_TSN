"""R149 probe: why is Fig.8 AoS+CQF == CQF bit-exactly in the reproduction?

User observation (2026-09-01): paper Fig.8 shows a small but nonzero
AoS+CQF vs CQF gap (digitized aos_eff: LB +1.17% / LP +0.72% /
HB +0.80% / HP +1.12%, artifacts/legacy_5g/logs/p99_fig8_paper_vs_repro.json), while the
reproduction's fig8 bars are bit-identical (verified: 12/12 combos).

This probe replays the production Fig.8 TSN scheduler branch
(reproduction/fig910.py _simulate_tsn_scheduler, carry_gateway_pending
path, multiplier=1) with instrumentation to locate where the AoS
advantage dies:

  arrived          gateway arrivals
  cap_trunc_*      pending > 24 (per-slot send cap) events
  stale            gw_wait > 2 discards (both schedulers)
  gate_discard     Algorithm-3 AoS gate discards (AoS only)
  sel_bind_slots   slots where pending > 3 (selection competition)
  injected / inject_fail / success

Mechanism hypothesis: the ONLY channel through which AoS can beat CQF
here is selection competition — when pending > 3, CQF's unbiased hash
pick can waste injection slots on doomed flows (remaining deadline
already < hop + wait + 1), crowding out viable flows. If pending <= 3
always, or doomed flows never coexist with selection binding, the two
schedulers are success-equivalent by construction.

Read-only probe: no production code is modified.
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

SCHEDULERS = ("cqf", "aos_cqf")


def replay(params, arrivals, scheduler: str) -> Counter:
    """Instrumented copy of the carry_gateway_pending scheduler branch."""
    is_aos = scheduler in {"aos_cqf", "aos"}
    gateway_capacity = params.tsn_queue_size  # multiplier = 1 (R67 fix)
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
            c["cap_trunc_flows"] += len(pending) - cap
            c["cap_trunc_slots"] += 1
            pending = pending[:cap]
        if not pending:
            continue
        fresh = [f for f in pending if not _is_stale_by_deadline(f, slot, params)]
        c["stale"] += len(pending) - len(fresh)
        pending = fresh
        if not pending:
            continue
        if len(pending) > gateway_capacity:
            c["sel_bind_slots"] += 1
            c["sel_bind_flow_excess"] += len(pending) - gateway_capacity

        if is_aos:
            ok = [
                f for f in pending
                if paper_aos_gate_allows(params, f, _gateway_arrival_slot(f, params))
            ]
            c["gate_discard"] += len(pending) - len(ok)
            pool = ok
            # 与生产代码一致: gate 淘汰流离开 pending, 不占容量
            pending = ok
        else:
            pool = pending
            c["cqf_would_gate_discard"] += sum(
                1 for f in pending
                if not paper_aos_gate_allows(params, f, _gateway_arrival_slot(f, params))
            )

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
            else:
                c["inject_fail"] += 1
    return c


def main() -> int:
    combos = [("poisson", "heavy", 300), ("beta", "heavy", 600)]
    for distribution, scenario, sf in combos:
        print(f"===== {scenario}_{distribution} ({sf}sf) =====", flush=True)
        stage = run_5g_stage(distribution, scenario, sf, "calibration", "artifacts/legacy_5g/models")
        params = stage["params"]
        for key in ("mcg_no_gb", "gb_enhanced"):
            print(f"  --- {key}: arrived {stage['arrivals_in_window'][key]} "
                  f"(5G-decoded {stage['n5g'][key]})", flush=True)
            results = {}
            for sched in SCHEDULERS:
                results[sched] = replay(params, stage["arrivals"][key], sched)
            for sched in SCHEDULERS:
                c = results[sched]
                print(f"    [{sched:8s}] success {c['success']:6d} | "
                      f"arrived {c['arrived']} stale {c['stale']} "
                      f"gate_disc {c['gate_discard']} inject {c['injected']} "
                      f"inject_fail {c['inject_fail']}", flush=True)
                print(f"               sel_bind_slots {c['sel_bind_slots']} "
                      f"(flow-excess {c['sel_bind_flow_excess']}) "
                      f"cap_trunc_slots {c['cap_trunc_slots']} "
                      f"cqf_would_gate_disc {c['cqf_would_gate_discard']}",
                      flush=True)
            s_c = results["cqf"]["success"]
            s_a = results["aos_cqf"]["success"]
            gap = 100.0 * (s_a - s_c) / s_c if s_c else 0.0
            print(f"    ==> AoS gap: {s_a - s_c} flows ({gap:+.3f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
