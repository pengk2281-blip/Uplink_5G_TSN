"""R67c Fig.9b Beta-gap decomposition diagnosis (2026-08-06).

目标: 定位 Fig.9b es_cl 场景 Beta/Poisson 增益在 40k->60k 崩塌的机理
(生产 pkl: Beta 71.85% vs Poisson 73.58%; 论文 82.22% / 70.29%, Beta > Poisson)。

三部分:
  A. 验证: 带计数器的调度器副本 vs 生产 fig910._simulate_tsn_scheduler,
     同一 arrivals 下 success/injected/arrived/discarded 必须完全一致。
  B. 丢弃路径分解 (gate / stale / cap) + 注入口径分解 (静态可行流中成功数、
     gw_wait 直方图、容量占用率), CQF 与 AoS 各负载各分布。
  C. 物理上界 (counterfactual, 非提案): 理想工作守恒 EDF 注入门控 ——
     只注入门控通过且"当下注入仍能赶上截止期"的流, 3 流/时隙, 无 gw_wait
     上限。回答: 在论文网关容量 (Q_size=3/时隙) 下, 任何注入策略最多能让
     多少流成功? 若理想上界下 Beta/Poisson 方向仍不反转, 则缺口是结构性的。

仅诊断, 不改动任何生产代码。输出 artifacts/legacy_5g/logs/r67c_fig9b_decomposition.json。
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
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints.generate_paper_figures_v2 import create_system  # noqa: E402
from reproduction.fig910 import (  # noqa: E402
    DEFAULT_GATEWAY_AOS_MODEL,
    TSN_GROUPS,
    _build_tsn_arrivals,
    _gateway_arrival_slot,
    _is_stale_by_deadline,
    _select_batch_unbiased,
    _simulate_tsn_scheduler,
    _tsn_hop_slots,
)
from reproduction.core.simulation_v4 import paper_aos_gate_allows  # noqa: E402

# False = 生产顺序 (P2.3, 2026-07-20): 先 stale 丢弃再 cap 截断。
# True  = Round 18 时期旧顺序: 先 cap 截断再 stale 丢弃 (敏感性分析用)。
CAP_FIRST = False


def _meets_deadline_copy(params, flow, slot: int) -> bool:
    """Exact copy of fig910._simulate_tsn_scheduler._meets_deadline logic."""
    generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
    hop_slots = _tsn_hop_slots(flow)
    processing_slots = hop_slots * params.tsn_processing_delay_per_hop
    cqf_alignment_slots = 1
    tsn_latency_us = (
        slot - generation_slot + hop_slots + processing_slots + cqf_alignment_slots
    ) * params.tsn_slot_duration_us
    return tsn_latency_us / 1000.0 <= flow.deadline


def simulate_with_counters(
    params,
    arrivals,
    scheduler: str,
    gateway_capacity_multiplier: int = 1,
    gateway_capacity_override=None,
    psfp_metering_alpha: float = 0.1,
) -> Dict:
    """Counter-instrumented copy of the production carry_gateway_pending branch.

    Must reproduce fig910._simulate_tsn_scheduler(arrivals, scheduler,
    preserve_arrival_slot=True, carry_gateway_pending=True,
    aos_priority_order=False) headline numbers EXACTLY (validated in Part A).
    Also computes the full production output set (latency_us, utilization
    modes) so it can serve as a drop-in stand-in for pipeline-level variant
    tests via monkeypatch.
    """
    from reproduction.fig910 import _utilization_modes

    success = 0
    latency_us: List[float] = []
    injected_total = 0
    attempted_injection_total = 0
    arrived_total = 0
    arrived_hop_uses = 0.0
    injected_hop_uses = 0.0
    success_hop_uses = 0.0
    discarded_hop_uses = 0.0
    tsn_slot_us = params.tsn_slot_duration_us
    gate_discards = 0
    stale_discards = 0
    cap_discards = 0
    injected_gate_feasible = 0      # injected flows that pass the static gate
    success_among_feasible = 0      # successes among statically feasible injected
    success_among_doomed = 0        # successes among statically doomed injected
    gw_wait_hist = {0: 0, 1: 0, 2: 0}
    batch_full_slots = 0
    active_slots = 0

    if gateway_capacity_override is not None:
        gateway_capacity = gateway_capacity_override
    else:
        gateway_capacity = params.tsn_queue_size * max(
            1, int(gateway_capacity_multiplier))
    is_aos = scheduler in {"aos_cqf", "aos"}

    arrivals_by_slot: Dict[int, List] = {}
    max_arrival_slot = 0
    for subframe_flows in arrivals:
        for flow in subframe_flows:
            gateway_arrival = _gateway_arrival_slot(flow, params)
            arrivals_by_slot.setdefault(gateway_arrival, []).append(copy.deepcopy(flow))
            max_arrival_slot = max(max_arrival_slot, gateway_arrival)

    pending: List = []
    max_deadline_slots = max(
        (int(np.ceil(flow.deadline / params.slot_duration_ms))
         for batch in arrivals for flow in batch),
        default=params.T_frame,
    )
    final_slot = max_arrival_slot + max_deadline_slots
    for global_slot in range(final_slot + 1):
        new_arrivals = arrivals_by_slot.get(global_slot, [])
        if new_arrivals:
            pending.extend(sorted(new_arrivals, key=lambda f: f.flow_id))
            arrived_total += len(new_arrivals)
            arrived_hop_uses += sum(_tsn_hop_slots(flow) for flow in new_arrivals)

        if not pending:
            continue
        active_slots += 1

        cqf_send_cap = gateway_capacity * params.T_frame
        if CAP_FIRST:
            # Round 18 时期旧顺序: 先 cap 截断 (到达时队列满则丢新流),
            # 再 stale 丢弃。
            if len(pending) > cqf_send_cap:
                excess = pending[cqf_send_cap:]
                cap_discards += len(excess)
                discarded_hop_uses += sum(_tsn_hop_slots(flow) for flow in excess)
                pending = pending[:cqf_send_cap]
            if not pending:
                continue
            fresh_pending = [
                flow for flow in pending
                if not _is_stale_by_deadline(flow, global_slot, params)
            ]
            stale = [flow for flow in pending
                     if flow.flow_id not in {x.flow_id for x in fresh_pending}]
            stale_discards += len(stale)
            discarded_hop_uses += sum(_tsn_hop_slots(flow) for flow in stale)
            pending = fresh_pending
            if not pending:
                continue
        else:
            fresh_pending = [
                flow for flow in pending
                if not _is_stale_by_deadline(flow, global_slot, params)
            ]
            stale = [flow for flow in pending
                     if flow.flow_id not in {x.flow_id for x in fresh_pending}]
            stale_discards += len(stale)
            discarded_hop_uses += sum(_tsn_hop_slots(flow) for flow in stale)
            pending = fresh_pending
            if not pending:
                continue

            if len(pending) > cqf_send_cap:
                excess = pending[cqf_send_cap:]
                cap_discards += len(excess)
                discarded_hop_uses += sum(_tsn_hop_slots(flow) for flow in excess)
                pending = pending[:cqf_send_cap]
            if not pending:
                continue

        if is_aos:
            discarded = [flow for flow in pending
                         if not paper_aos_gate_allows(
                             params, flow, _gateway_arrival_slot(flow, params))]
            discarded_ids = {flow.flow_id for flow in discarded}
            gate_discards += len(discarded)
            discarded_hop_uses += sum(_tsn_hop_slots(flow) for flow in discarded)
            candidates = [flow for flow in pending if flow.flow_id not in discarded_ids]
            pending = candidates
            batch = _select_batch_unbiased(candidates, gateway_capacity, global_slot)
        else:
            batch = _select_batch_unbiased(pending, gateway_capacity, global_slot)

        if not batch:
            continue
        if len(batch) == gateway_capacity:
            batch_full_slots += 1

        selected_ids = {flow.flow_id for flow in batch}
        pending = [flow for flow in pending if flow.flow_id not in selected_ids]
        attempted_injection_total += len(batch)
        injected_total += len(batch)
        for flow in batch:
            hop_slots = _tsn_hop_slots(flow)
            injected_hop_uses += hop_slots
            generation_slot = int(round(
                flow.generation_time / params.slot_duration_ms))
            latency_us.append(
                (global_slot - generation_slot + hop_slots) * tsn_slot_us)
            gw_wait = global_slot - _gateway_arrival_slot(flow, params)
            gw_wait_hist[min(2, max(0, gw_wait))] = gw_wait_hist.get(
                min(2, max(0, gw_wait)), 0) + 1
            feasible = paper_aos_gate_allows(
                params, flow, _gateway_arrival_slot(flow, params))
            if feasible:
                injected_gate_feasible += 1
            ok = _meets_deadline_copy(params, flow, global_slot)
            if ok:
                success += 1
                success_hop_uses += hop_slots
                if feasible:
                    success_among_feasible += 1
                else:
                    success_among_doomed += 1

    modes = _utilization_modes(
        success,
        injected_total,
        success_hop_uses,
        injected_hop_uses,
        discarded_hop_uses,
        arrived_hop_uses,
        psfp_metering_alpha,
        gateway_capacity * params.T_frame * len(arrivals),
    )
    return {
        "success": float(success),
        "latency_us": float(np.mean(latency_us)) if latency_us else 0.0,
        "utilization": modes["forwarding_only"],
        "utilization_modes": modes,
        "injected": float(injected_total),
        "attempted": float(attempted_injection_total),
        "arrived": float(arrived_total),
        "discarded": float(gate_discards + stale_discards + cap_discards),
        "gate_discards": gate_discards,
        "stale_discards": stale_discards,
        "cap_discards": cap_discards,
        "injected_gate_feasible": injected_gate_feasible,
        "success_among_feasible": success_among_feasible,
        "success_among_doomed": success_among_doomed,
        "gw_wait_hist": gw_wait_hist,
        "batch_full_slots": batch_full_slots,
        "active_slots": active_slots,
    }


def ideal_edf_upper_bound(params, arrivals) -> Dict:
    """Counterfactual physical upper bound for AoS-enhanced CQF success.

    Gate-passing flows only; per slot admit up to Q_size flows that would
    still meet deadline if injected NOW (predictive admission); EDF order.
    Waiting never helps a flow, so greedy admission is optimal: no work-
    conserving or preemptive policy under 3 flows/slot can exceed this.
    NOT a proposal — a physics ceiling used to test whether the Beta gap
    is structural or policy-induced.
    """
    cap = params.tsn_queue_size
    by_slot: Dict[int, List] = {}
    max_arrival_slot = 0
    max_deadline_slots = params.T_frame
    for subframe_flows in arrivals:
        for flow in subframe_flows:
            if not paper_aos_gate_allows(
                    params, flow, _gateway_arrival_slot(flow, params)):
                continue  # static gate discard (same as production AoS)
            gslot = _gateway_arrival_slot(flow, params)
            by_slot.setdefault(gslot, []).append(flow)
            max_arrival_slot = max(max_arrival_slot, gslot)
            max_deadline_slots = max(
                max_deadline_slots,
                int(np.ceil(flow.deadline / params.slot_duration_ms)))

    pending: List = []
    success = 0
    injected = 0
    wait_doomed = 0
    for global_slot in range(max_arrival_slot + max_deadline_slots + 1):
        pending.extend(by_slot.get(global_slot, []))
        if not pending:
            continue
        still_ok = []
        for flow in pending:
            if _meets_deadline_copy(params, flow, global_slot):
                still_ok.append(flow)
            else:
                wait_doomed += 1
        pending = still_ok
        pending.sort(key=lambda f: (f.deadline, f.flow_id))
        batch = pending[:cap]
        pending = pending[cap:]
        success += len(batch)
        injected += len(batch)
    return {
        "success": success,
        "injected": injected,
        "wait_doomed": wait_doomed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loads", default="20000,30000,40000,45000,50000,60000")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--cap-first", action="store_true",
                    help="敏感性变体: 用 Round 18 旧顺序 (先 cap 再 stale)")
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts/legacy_5g/logs" / "r67c_fig9b_decomposition.json"))
    args = ap.parse_args()

    global CAP_FIRST
    CAP_FIRST = args.cap_first
    if CAP_FIRST:
        print("[variant] CAP_FIRST=True (Round 18 旧顺序), 跳过与生产的等价验证")
        args.skip_validate = True

    loads = [int(x) for x in args.loads.split(",") if x.strip()]
    params, _, _, _ = create_system()
    flow_types = TSN_GROUPS["es_cl"]

    # ---- Part A: validation on one representative combo -------------------
    if not args.skip_validate:
        np.random.seed(20260806)
        arrivals = _build_tsn_arrivals(
            params, 30000, "beta", flow_types, args.subframes,
            DEFAULT_GATEWAY_AOS_MODEL)
        for scheduler in ("aos_cqf", "cqf"):
            prod = _simulate_tsn_scheduler(
                params, arrivals, scheduler,
                preserve_arrival_slot=True, carry_gateway_pending=True,
                aos_priority_order=False)
            mine = simulate_with_counters(params, arrivals, scheduler)
            for key in ("success", "injected", "arrived", "discarded"):
                assert prod[key] == mine[key], (
                    f"VALIDATION FAIL {scheduler}.{key}: "
                    f"prod={prod[key]} mine={mine[key]}")
            print(f"[validate] {scheduler}: success={prod['success']:.0f} "
                  f"injected={prod['injected']:.0f} "
                  f"discarded={prod['discarded']:.0f}  OK")

    # ---- Part B/C: sweep ---------------------------------------------------
    results: Dict = {}
    for load in loads:
        results[load] = {}
        for dist in ("beta", "poisson"):
            agg: Dict[str, List[float]] = {}

            def acc(name, value):
                agg.setdefault(name, []).append(float(value))

            for trial in range(args.trials):
                np.random.seed(1000 * load + trial)
                arrivals = _build_tsn_arrivals(
                    params, load, dist, flow_types, args.subframes,
                    DEFAULT_GATEWAY_AOS_MODEL)
                aos = simulate_with_counters(params, arrivals, "aos_cqf")
                cqf = simulate_with_counters(params, arrivals, "cqf")
                ideal = ideal_edf_upper_bound(params, arrivals)
                for tag, res in (("aos", aos), ("cqf", cqf)):
                    for key, value in res.items():
                        if key == "utilization_modes":
                            continue
                        if key == "gw_wait_hist":
                            for w in (0, 1, 2):
                                acc(f"{tag}_gw{w}", value[w])
                        else:
                            acc(f"{tag}_{key}", value)
                acc("ideal_success", ideal["success"])
                acc("ideal_injected", ideal["injected"])
                acc("ideal_wait_doomed", ideal["wait_doomed"])
            row = {key: float(np.mean(vals)) for key, vals in agg.items()}
            row["aos_gain_pct"] = (
                (row["aos_success"] - row["cqf_success"]) / row["cqf_success"] * 100.0)
            row["ideal_gain_pct"] = (
                (row["ideal_success"] - row["cqf_success"]) / row["cqf_success"] * 100.0)
            results[load][dist] = row
            print(f"[{load:>6}] {dist:<8} CQF={row['cqf_success']:8.1f} "
                  f"AoS={row['aos_success']:8.1f} gain={row['aos_gain_pct']:6.2f}%  "
                  f"ideal={row['ideal_success']:8.1f} "
                  f"ideal_gain={row['ideal_gain_pct']:6.2f}%  "
                  f"AoS gate/stale/cap={row['aos_gate_discards']:.0f}/"
                  f"{row['aos_stale_discards']:.0f}/{row['aos_cap_discards']:.0f}  "
                  f"CQF stale/cap={row['cqf_stale_discards']:.0f}/"
                  f"{row['cqf_cap_discards']:.0f}")

    print("\n" + "=" * 78)
    print("policy_loss = ideal - production AoS (可通过注入策略挽回的流数上限)")
    for load in loads:
        for dist in ("beta", "poisson"):
            row = results[load][dist]
            loss = row["ideal_success"] - row["aos_success"]
            print(f"[{load:>6}] {dist:<8} loss={loss:7.1f} "
                  f"({loss / max(1.0, row['ideal_success']) * 100.0:4.1f}% of ideal)  "
                  f"feasible-injected succ rate = "
                  f"{row['aos_success_among_feasible'] / max(1.0, row['aos_injected_gate_feasible']) * 100.0:4.1f}%  "
                  f"batch-full = {row['aos_batch_full_slots']:.0f}/"
                  f"{row['aos_active_slots']:.0f} slots")

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "loads": loads,
            "trials": args.trials,
            "subframes": args.subframes,
            "group": "es_cl",
            "gateway_aos_model": DEFAULT_GATEWAY_AOS_MODEL,
            "note": "diagnostic only; ideal_edf is a counterfactual upper bound",
        },
        'results': results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
