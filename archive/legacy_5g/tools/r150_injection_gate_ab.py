"""R150 probe: is Round 15's injection-time-gate falsification STALE?

User hypothesis (2026-09-01): the +200% Fig.9(b) blowup that killed the
injection-time gate semantics was measured 2026-07-18, BEFORE Round 18
unbiased selection, R67 gateway-capacity multiplier=1, R67c cap-first
order, and R70 AoS tail calibration. Under CURRENT production code the
injection-time semantics might now satisfy BOTH Fig.9(b) (+82%/+70%)
and Fig.8 (+0.7-1.2%) simultaneously.

Method: ONE replay engine (faithful copy of the production
_simulate_tsn_scheduler carry_gateway_pending branch, validated against
production pkl numbers) with the gate-timing parameterized:

  mode="cqf"        no gate (plain CQF baseline)
  mode="arrival"    Algorithm-3 gate at gateway ARRIVAL slot (production)
  mode="injection"  gate evaluated at the CURRENT slot each turn
                    (g_m(t) includes accumulated gateway wait)

Part A (Fig.9/10): full production sweep replicated bit-exactly
(seed_all(42), TSN_GROUPS order, count->dist->trial iteration, 12
injection counts x 2 dists x 10 trials, stratified_with_tail model) so
arrival-mode results cross-validate against the production pkl.

Part B (Fig.8): r67 5G-stage arrivals (calibration agent,
heavy_poisson 300sf + heavy_beta 600sf), same 3 modes.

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

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.fig910 import (  # noqa: E402
    TSN_GROUPS,
    _arrival_counts,
    _build_tsn_arrivals,
    _gateway_arrival_slot,
    _is_stale_by_deadline,
    _select_batch_unbiased,
    _tsn_hop_slots,
)
from reproduction.core.simulation_v4 import paper_aos_gate_allows  # noqa: E402

INJECTION_COUNTS = [5000, 10000, 15000, 20000, 25000, 30000, 35000,
                    40000, 45000, 50000, 55000, 60000]
TSN_TRIALS = 10
GATEWAY_AOS_MODEL = "stratified_with_tail"


def replay(params, arrivals, mode: str) -> Counter:
    """Faithful copy of the carry_gateway_pending scheduler branch.

    mode: "cqf" | "arrival" | "injection" (see module docstring).
    """
    is_aos = mode in ("arrival", "injection")
    gateway_capacity = params.tsn_queue_size  # multiplier = 1 (R67)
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
            pending = pending[:cap]
        if not pending:
            continue
        fresh = [f for f in pending if not _is_stale_by_deadline(f, slot, params)]
        c["stale"] += len(pending) - len(fresh)
        pending = fresh
        if not pending:
            continue

        if is_aos:
            if mode == "arrival":
                # production semantics: gate evaluated with the ARRIVAL slot
                ok = [f for f in pending
                      if paper_aos_gate_allows(
                          params, f, _gateway_arrival_slot(f, params))]
            else:
                # injection-time semantics: gate evaluated with the CURRENT
                # slot -> g_m(t) includes accumulated gateway wait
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
            else:
                c["inject_fail"] += 1
    return c


def part_a_fig910() -> dict:
    """Full production-replica sweep; arrival-mode cross-validates pkl."""
    print("=" * 30, "Part A: Fig.9/10 sweep", "=" * 30, flush=True)
    gp.seed_all(42)
    params, _, _, _ = gp.create_system()
    results = {}  # (group, dist, count) -> {mode: [trial successes]}
    t0 = time.time()
    for group_name, flow_types in TSN_GROUPS.items():
        for count in INJECTION_COUNTS:
            for dist in ("beta", "poisson"):
                succ = {"cqf": [], "arrival": [], "injection": []}
                disc = {"arrival": 0, "injection": 0}
                for _ in range(TSN_TRIALS):
                    arrivals = _build_tsn_arrivals(
                        params, count, dist, flow_types,
                        gp.DEFAULT_SUBFRAMES if hasattr(gp, "DEFAULT_SUBFRAMES")
                        else 1000,
                        GATEWAY_AOS_MODEL,
                    )
                    arrivals_copy = [[copy.deepcopy(f) for f in b] for b in arrivals]
                    for mode in succ:
                        c = replay(params, arrivals_copy, mode)
                        succ[mode].append(c["success"])
                        if mode in disc:
                            disc[mode] += c["gate_discard"]
                results[(group_name, dist, count)] = {
                    **{m: float(np.mean(v)) for m, v in succ.items()},
                    "gate_discard_arrival": disc["arrival"],
                    "gate_discard_injection": disc["injection"],
                }
                if count in (30000, 60000):
                    r = results[(group_name, dist, count)]
                    g_arr = 100 * (r["arrival"] / r["cqf"] - 1)
                    g_inj = 100 * (r["injection"] / r["cqf"] - 1)
                    print(f"  {group_name}/{dist}@{count}: cqf {r['cqf']:.0f} "
                          f"arr {r['arrival']:.0f} ({g_arr:+.1f}%) "
                          f"inj {r['injection']:.0f} ({g_inj:+.1f}%) "
                          f"gate_disc arr/inj {disc['arrival']}/{disc['injection']}",
                          flush=True)
    print(f"  [sweep done in {time.time()-t0:.0f}s]", flush=True)
    return {f"{g}|{d}|{c}": v for (g, d, c), v in results.items()}


def part_b_fig8() -> dict:
    print("=" * 30, "Part B: Fig.8 path", "=" * 30, flush=True)
    from r67_e2e_transmission_diagnosis import run_5g_stage
    out = {}
    for distribution, scenario, sf in [("poisson", "heavy", 300),
                                        ("beta", "heavy", 600)]:
        stage = run_5g_stage(distribution, scenario, sf, "calibration", "artifacts/legacy_5g/models")
        params = stage["params"]
        for key in ("mcg_no_gb", "gb_enhanced"):
            res = {}
            for mode in ("cqf", "arrival", "injection"):
                arrivals_copy = [[copy.deepcopy(f) for f in b]
                                 for b in stage["arrivals"][key]]
                c = replay(params, arrivals_copy, mode)
                res[mode] = dict(c)
            s_c, s_a, s_i = (res[m]["success"] for m in ("cqf", "arrival", "injection"))
            out[f"{scenario}_{distribution}|{key}"] = {
                "cqf": s_c, "arrival": s_a, "injection": s_i,
                "gain_arrival_pct": 100 * (s_a / s_c - 1),
                "gain_injection_pct": 100 * (s_i / s_c - 1),
                "gate_discard_injection": res["injection"]["gate_discard"],
            }
            print(f"  {scenario}_{distribution}/{key}: cqf {s_c} "
                  f"arr {s_a} ({100*(s_a/s_c-1):+.3f}%) "
                  f"inj {s_i} ({100*(s_i/s_c-1):+.3f}%) "
                  f"inj-gate-discards {res['injection']['gate_discard']}",
                  flush=True)
    return out


def main() -> int:
    log = {"part_a": part_a_fig910(), "part_b": part_b_fig8()}
    out_path = ROOT / "artifacts/legacy_5g/logs" / "r150_injection_gate_ab.json"
    out_path.write_text(json.dumps(log, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
