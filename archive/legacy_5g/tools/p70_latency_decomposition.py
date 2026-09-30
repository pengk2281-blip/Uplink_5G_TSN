"""P70 latency decomposition: 分解 Fig.10(a) cl_la 场景复现时延的构成.

分解 _actual_tsn_latency_us = (aos + gw_wait + hop_slots) * 125us:
  - aos: 5G 侧时延 (gateway arrival - generation)
  - gw_wait: gateway 排队 (injection - gateway arrival)
  - hop_slots: TSN 侧跳数转发
对照论文 digitized 值 (panel a: 627-742us) 反推论文口径.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.fig910 import (  # noqa: E402
    TSN_GROUPS,
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
)
from reproduction.core.system_model_v3 import SystemParameters  # noqa: E402


def decompose(params, arrivals, scheduler: str) -> dict:
    """复刻 _simulate_tsn_scheduler 的 preserve_arrival_slot=True 路径, 记录分解."""
    from reproduction.fig910 import _gateway_arrival_slot, _tsn_hop_slots, \
        _is_stale_by_deadline, _select_batch_unbiased

    gateway_capacity = params.tsn_queue_size
    is_aos = scheduler in {"aos_cqf", "aos"}

    arrivals_by_slot = defaultdict(list)
    max_arrival_slot = 0
    for subframe_flows in arrivals:
        for flow in subframe_flows:
            ga = _gateway_arrival_slot(flow, params)
            arrivals_by_slot[ga].append(flow)
            max_arrival_slot = max(max_arrival_slot, ga)

    aos_vals, wait_vals, hop_vals, lat_vals = [], [], [], []
    lat_gw, lat_gw_align = [], []
    pending = []
    final_slot = max_arrival_slot + 40
    for global_slot in range(final_slot + 1):
        pending.extend(arrivals_by_slot.get(global_slot, []))
        if not pending:
            continue
        cap = gateway_capacity * params.T_frame
        if len(pending) > cap:
            pending = pending[:cap]
        fresh = [f for f in pending if not _is_stale_by_deadline(f, global_slot, params)]
        pending = fresh
        if not pending:
            continue
        if is_aos:
            from reproduction.fig910 import paper_aos_gate_allows
            cand = [f for f in pending if paper_aos_gate_allows(params, f, _gateway_arrival_slot(f, params))]
        else:
            cand = pending
        if not cand:
            continue
        batch = _select_batch_unbiased(cand, gateway_capacity, global_slot) \
            if len(cand) > gateway_capacity else list(cand)
        sel_ids = {f.flow_id for f in batch}
        pending = [f for f in pending if f.flow_id not in sel_ids]
        for flow in batch:
            gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
            ga = _gateway_arrival_slot(flow, params)
            hop = _tsn_hop_slots(flow)
            aos_vals.append(ga - gen_slot)
            wait_vals.append(global_slot - ga)
            hop_vals.append(hop)
            lat_vals.append((global_slot - gen_slot + hop) * params.tsn_slot_duration_us)
            # 论文口径候选: 不含 5G 侧 aos (从 gateway arrival 起算)
            lat_gw.append((global_slot - ga + hop) * params.tsn_slot_duration_us)
            lat_gw_align.append((global_slot - ga + hop + 1) * params.tsn_slot_duration_us)
    return {
        "n": len(lat_vals),
        "aos_avg": float(np.mean(aos_vals)),
        "wait_avg": float(np.mean(wait_vals)),
        "hop_avg": float(np.mean(hop_vals)),
        "lat_avg_us": float(np.mean(lat_vals)),
        "lat_gw_us": float(np.mean(lat_gw)),
        "lat_gw_align_us": float(np.mean(lat_gw_align)),
        "lat_paper_formula_check": (np.mean(aos_vals) + np.mean(wait_vals) + np.mean(hop_vals)) * params.tsn_slot_duration_us,
    }


def main() -> int:
    params = SystemParameters()
    print(f"T_frame={params.T_frame}, slot_ms={params.slot_duration_ms}, "
          f"tsn_slot_us={params.tsn_slot_duration_us}, Q_size={params.tsn_queue_size}")
    for group in ("cl_la", "es_cl"):
        for count in (10000, 60000):
            for dist in ("beta", "poisson"):
                arrivals = _build_tsn_arrivals(
                    params, count, dist, TSN_GROUPS[group], 1000, "stratified_frame")
                for sched in ("cqf", "aos_cqf"):
                    r = decompose(params, arrivals, sched)
                    print(f"{group} {dist} x={count} {sched}: n={r['n']} "
                          f"aos={r['aos_avg']:.2f} wait={r['wait_avg']:.2f} "
                          f"hop={r['hop_avg']:.2f} | full={r['lat_avg_us']:.0f} "
                          f"gw={r['lat_gw_us']:.0f} gw+align={r['lat_gw_align_us']:.0f}us")
    print("\n论文 panel a digitized: x=10000 ~627-643us, x=60000 ~718-742us")
    print("论文 panel b digitized: CQF 551-655us, AoS 548-631us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
