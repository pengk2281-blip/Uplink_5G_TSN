"""
Comprehensive Comparative Study Benchmark for 5G-TSN Uplink Scheduling
(面向顶级一区期刊的多样性外部对比基线评测实验套件)

Evaluates:
1. Gateway Bridge Schedulers:
   - FCFS (First-Come First-Served): classic FIFO queueing
   - Strict Priority (SP / IEEE 802.1Q 8-priority): ES (P0) > CL (P1) > LA (P2)
   - Pure EDF (Classic Liu & Layland Earliest Deadline First): deadline without freshness window truncation
   - LLF (Least Laxity First / Minimum Slack First): dynamic laxity L(t) = D - elapsed - hop*T_cqf
   - Hash-Unbiased: Zhao et al. (IEEE TCCN 2026) paper default
   - f-EDF (Proposed): Freshness-aware Batch-Optimal Earliest Expiry First

2. Integrated Full-Stack Architectures:
   - Stack 1 (Standard Industrial Stack): SCG + Strict Priority (SP)
   - Stack 2 (Classic Distributed Stack): SCG + FCFS
   - Stack 3 (Zhao et al. IEEE TCCN 2026 SOTA): GB-Enhanced Aligned + Hash-Unbiased AoS-CQF
   - Stack 4 (Advanced Real-Time Heuristic): GB-Enhanced Aligned + LLF AoS-CQF
   - Stack 5 (Our Proposed Unified Architecture): ABP + GB-Enhanced + f-EDF AoS-CQF

Outputs:
- artifacts/legacy_5g/logs/extended_comparative_study_summary.json
- Formatted comparative study tables for manuscript inclusion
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
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Any, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

# Load internal tools safely
def _load_tool(name: str, filename: str):
    p = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

_r170 = _load_tool("perturb_load_phase_control_probe", "perturb_load_phase_control.py")
r142 = _load_tool("r142_probe", "r142_fig8_e2e_decomposition.py")

from reproduction.core import simulation_v4
from reproduction.entrypoints import generate_paper_figures_v2 as gp
from reproduction import fig67
from reproduction.fig910 import (
    _gateway_arrival_slot, _tsn_hop_slots, _is_stale_by_deadline,
    _select_batch_unbiased, paper_aos_gate_allows
)

LoadPhaseFlowGenerator = _r170.LoadPhaseFlowGenerator
audit_generator = _r170.audit_generator

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}

def _ci95(xs: List[float]) -> Tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = mean(xs)
    if n == 1:
        return m, 0.0
    s = stdev(xs)
    t_val = T95.get(n - 1, 1.96)
    h = t_val * s / math.sqrt(n)
    return m, h


def replay_gateway_policy(params, arrivals, scheduler: str = "aos_cqf",
                           gw_policy: str = "fedf") -> Dict[str, Any]:
    """
    Simulate gateway bridge under 6 different scheduling policies:
    - 'fcfs': First-Come First-Served
    - 'sp': Strict Priority (ES=0 > CL=1 > LA=2)
    - 'pure_edf': Classic Earliest Deadline First (no freshness truncation)
    - 'llf': Least Laxity First (minimum remaining slack)
    - 'hash_unbiased': Zhao et al. pseudo-random batch
    - 'fedf': Proposed Freshness-aware Earliest Expiry First
    """
    gateway_capacity = params.tsn_queue_size
    is_aos = scheduler in {"aos_cqf", "aos"}
    tsn_slot_us = params.tsn_slot_duration_us
    T_frame = params.T_frame

    def _deadline_latency_us(flow, slot):
        generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
        hop_slots = _tsn_hop_slots(flow)
        processing_slots = hop_slots * params.tsn_processing_delay_per_hop
        return (slot - generation_slot + hop_slots + processing_slots + 1) * tsn_slot_us

    def _meets_deadline(flow, slot):
        return _deadline_latency_us(flow, slot) / 1000.0 <= flow.deadline

    def _last_feasible_slot(flow):
        generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
        hop_slots = _tsn_hop_slots(flow)
        processing_slots = hop_slots * params.tsn_processing_delay_per_hop
        d_slots = flow.deadline * 1000.0 / tsn_slot_us
        return generation_slot + d_slots - hop_slots - processing_slots - 1.0

    def _expiry(flow):
        arrival = _gateway_arrival_slot(flow, params)
        return min(arrival + 2.0, _last_feasible_slot(flow))

    def _abs_deadline(flow):
        gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
        d_slots = flow.deadline / params.slot_duration_ms
        return gen_slot + d_slots

    success = 0
    arrived_total = 0
    injected_total = 0
    discarded_cap = 0
    discarded_stale = 0
    discarded_purge = 0
    discarded_aos = 0
    deadline_miss = 0

    arrivals_by_slot: dict = {}
    max_arrival_slot = 0
    for subframe_flows in arrivals:
        for flow in subframe_flows:
            gateway_arrival = _gateway_arrival_slot(flow, params)
            arrivals_by_slot.setdefault(gateway_arrival, []).append(flow)
            max_arrival_slot = max(max_arrival_slot, gateway_arrival)

    pending = []
    max_deadline_slots = max(
        (int(np.ceil(flow.deadline / params.slot_duration_ms))
         for batch in arrivals for flow in batch),
        default=T_frame,
    )
    final_slot = max_arrival_slot + max_deadline_slots

    for global_slot in range(final_slot + 1):
        new_arrivals = arrivals_by_slot.get(global_slot, [])
        if new_arrivals:
            pending.extend(sorted(new_arrivals, key=lambda f: f.flow_id))
            arrived_total += len(new_arrivals)

        if not pending:
            continue

        # Proactive deadline purge for f-EDF
        if gw_policy == "fedf":
            fresh = [f for f in pending if _meets_deadline(f, global_slot)]
            purged = [f for f in pending if not _meets_deadline(f, global_slot)]
            discarded_purge += len(purged)
            pending = fresh

        if not pending:
            continue

        # Buffer capacity limit
        cqf_send_cap = gateway_capacity * T_frame
        if len(pending) > cqf_send_cap:
            excess = pending[cqf_send_cap:]
            discarded_cap += len(excess)
            pending = pending[:cqf_send_cap]

        if not pending:
            continue

        # Freshness / stale detection
        fresh_pending = [
            f for f in pending if not _is_stale_by_deadline(f, global_slot, params)
        ]
        fresh_ids = {f.flow_id for f in fresh_pending}
        stale = [f for f in pending if f.flow_id not in fresh_ids]
        discarded_stale += len(stale)
        pending = fresh_pending

        if not pending:
            continue

        # AoS Gate filtering if enabled
        if is_aos:
            discarded = [
                f for f in pending
                if not paper_aos_gate_allows(params, f, _gateway_arrival_slot(f, params))
            ]
            discarded_ids = {f.flow_id for f in discarded}
            candidates = [f for f in pending if f.flow_id not in discarded_ids]
            discarded_aos += len(discarded)
            pending = candidates

        if not pending:
            continue

        # Batch Selection according to policy
        if gw_policy == "hash_unbiased":
            batch = _select_batch_unbiased(pending, gateway_capacity, global_slot)
        elif gw_policy == "fcfs":
            ordered = sorted(
                pending,
                key=lambda f: (_gateway_arrival_slot(f, params), f.generation_time, f.flow_id)
            )
            batch = ordered[:gateway_capacity]
        elif gw_policy == "sp":
            # Priority: ES (0) > CL (1) > LA (2)
            ordered = sorted(
                pending,
                key=lambda f: (f.flow_type.value, _gateway_arrival_slot(f, params), f.flow_id)
            )
            batch = ordered[:gateway_capacity]
        elif gw_policy == "pure_edf":
            ordered = sorted(pending, key=lambda f: (_abs_deadline(f), f.flow_id))
            batch = ordered[:gateway_capacity]
        elif gw_policy == "llf":
            # Laxity L(t) = last_feasible_slot - global_slot
            ordered = sorted(pending, key=lambda f: (_last_feasible_slot(f), f.flow_id))
            batch = ordered[:gateway_capacity]
        elif gw_policy == "fedf":
            ordered = sorted(pending, key=lambda f: (_expiry(f), f.flow_id))
            batch = ordered[:gateway_capacity]
        else:
            raise ValueError(f"Unknown gw_policy: {gw_policy}")

        if not batch:
            continue

        selected_ids = {f.flow_id for f in batch}
        pending = [f for f in pending if f.flow_id not in selected_ids]
        injected_total += len(batch)

        for flow in batch:
            if _meets_deadline(flow, global_slot):
                success += 1
            else:
                deadline_miss += 1

    return {
        "success": success,
        "arrived": arrived_total,
        "injected": injected_total,
        "discarded_cap": discarded_cap,
        "discarded_stale": discarded_stale,
        "discarded_purge": discarded_purge,
        "discarded_aos": discarded_aos,
        "deadline_miss": deadline_miss,
    }


def run_single_simulation(
    scenario: str = "heavy",
    distribution: str = "beta",
    num_subframes: int = 100,
    phi: float = 0.75,
    scheme: str = "gb_enhanced",
    phase_mode: str = "slot0_r155",
    seed: int = 42,
    num_devices: int = 10000,
) -> Tuple[int, int, List[List[Any]], Any]:
    """Execute 5G access simulation and return offered flows, 5G decoded count, TSN arrival batches, and params."""
    gp.seed_all(seed)
    np.random.seed(seed)

    t_sub = fig67.paper_t_sub(distribution, scenario)
    sim = fig67.make_sim_from_profile(
        num_devices, num_subframes, distribution, scenario, t_sub, "paper_public"
    )

    gen = LoadPhaseFlowGenerator.from_generator(
        sim.flow_generator, phi,
        load_mode="budget_constant",
        phase_mode=phase_mode,
        phase_seed=seed,
    )
    sim.flow_generator = gen
    audit = audit_generator(gen, num_subframes)
    params = sim.params

    frameworks = simulation_v4.create_mcg_frameworks(
        params, sim.channel_model, sim.frame_structure, sim.sic_decoder
    )
    inner = frameworks[scheme]

    arrivals: List[List[Any]] = [[] for _ in range(num_subframes)]
    gb_total_5g = 0

    for sf_idx in range(num_subframes):
        flows_data = gen.generate_flows(sf_idx, num_subframes)
        if not flows_data:
            continue
        devices, flows_list = zip(*flows_data)
        access_rng_state = np.random.get_state()
        flows_gb = simulation_v4._clone_flows(list(flows_list))
        np.random.set_state(access_rng_state)

        res, _ = inner.process_subframe(list(devices), flows_gb, sf_idx)
        gb_total_5g += simulation_v4.fig67_success_count(
            flows_gb, res, params.slot_duration_ms, "bs_decoded"
        )

        best = gp._best_transmission_results(res)
        for result in best.values():
            tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
            if tsn_flow is not None:
                entry_slot = int(round(tsn_flow.generation_time / params.slot_duration_ms))
                entry_subframe = entry_slot // params.T_frame
                if 0 <= entry_subframe < num_subframes:
                    arrivals[entry_subframe].append(tsn_flow)

        np.random.set_state(access_rng_state)

    offered = int(audit.get("total", 0))
    return offered, int(gb_total_5g), arrivals, params


def evaluate_comparative_study(
    subframes: int = 100,
    seeds: List[int] = [42, 43, 44, 45, 46],
    scenarios: List[Tuple[str, str]] = [("heavy", "beta"), ("heavy", "poisson")],
) -> Dict[str, Any]:
    print("=" * 85)
    print("5G-TSN 跨域联合调度外部对比基线评测实验 (Comprehensive Comparative Study)")
    print(f"评测配置: Subframes={subframes}, Seeds={seeds}, Phi=0.75 (工业混合流)")
    print("=" * 85)

    all_results = {}

    # -------------------------------------------------------------------------
    # PART 1: Gateway Bridge Schedulers Comparative Study
    # Evaluated under Aligned (Zhao et al.) and ABP (Proposed) on GB-Enhanced
    # -------------------------------------------------------------------------
    gw_policies = ["fcfs", "sp", "pure_edf", "llf", "hash_unbiased", "fedf"]
    policy_labels = {
        "fcfs": "FCFS (FIFO)",
        "sp": "Strict Priority (SP)",
        "pure_edf": "Pure Classic EDF",
        "llf": "Least Laxity First (LLF)",
        "hash_unbiased": "Hash-Unbiased (Zhao SOTA)",
        "fedf": "f-EDF (Proposed Ours)",
    }

    gateway_study = {}

    for scen, dist in scenarios:
        scen_key = f"{scen}_{dist}"
        gateway_study[scen_key] = {"aligned": {}, "abp": {}}

        for phase_label, phase_mode in [("aligned", "slot0_r155"), ("abp", "balance4")]:
            print(f"\n>>> [Part 1] 网关调度基线对比: {scen.upper()} ({dist.upper()}) | 相位: {phase_label.upper()} <<<")
            header = f"{'Gateway Policy':<26} | {'E2E Success (Mean +- CI)':<25} | {'Rate (%)':<10} | {'Cap Disc':<10} | {'Stale Disc':<10}"
            print("-" * len(header))
            print(header)
            print("-" * len(header))

            # Store per-policy lists across seeds
            per_policy_runs = {p: {"success": [], "rate": [], "cap": [], "stale": []} for p in gw_policies}

            for seed in seeds:
                offered, n5g, arrivals, params = run_single_simulation(
                    scenario=scen,
                    distribution=dist,
                    num_subframes=subframes,
                    phi=0.75,
                    scheme="gb_enhanced",
                    phase_mode=phase_mode,
                    seed=seed,
                )

                for pol in gw_policies:
                    res = replay_gateway_policy(params, arrivals, scheduler="aos_cqf", gw_policy=pol)
                    rate = (res["success"] / offered * 100.0) if offered > 0 else 0.0
                    per_policy_runs[pol]["success"].append(res["success"])
                    per_policy_runs[pol]["rate"].append(rate)
                    per_policy_runs[pol]["cap"].append(res["discarded_cap"])
                    per_policy_runs[pol]["stale"].append(res["discarded_stale"] + res["discarded_purge"])

            summary_pol = {}
            for pol in gw_policies:
                m_succ, h_succ = _ci95(per_policy_runs[pol]["success"])
                m_rate, h_rate = _ci95(per_policy_runs[pol]["rate"])
                m_cap, _ = _ci95(per_policy_runs[pol]["cap"])
                m_stale, _ = _ci95(per_policy_runs[pol]["stale"])

                summary_pol[pol] = {
                    "e2e_success_mean": round(m_succ, 1),
                    "e2e_success_ci95": round(h_succ, 1),
                    "rate_pct_mean": round(m_rate, 2),
                    "rate_pct_ci95": round(h_rate, 2),
                    "cap_discards_mean": round(m_cap, 1),
                    "stale_discards_mean": round(m_stale, 1),
                }

                succ_str = f"{m_succ:.1f} +- {h_succ:.1f}"
                rate_str = f"{m_rate:.2f}%"
                print(f"{policy_labels[pol]:<26} | {succ_str:<25} | {rate_str:<10} | {m_cap:<10.1f} | {m_stale:<10.1f}")

            gateway_study[scen_key][phase_label] = summary_pol

    # -------------------------------------------------------------------------
    # PART 2: Full-Stack Integrated End-to-End Architectures
    # -------------------------------------------------------------------------
    full_stacks = [
        ("Stack_1_Industrial", "scg", "slot0_r155", "sp", "3GPP Rel-16 SCG + IEEE 802.1Q SP"),
        ("Stack_2_Distributed", "scg", "slot0_r155", "fcfs", "3GPP SCG + Classic FCFS Bridge"),
        ("Stack_3_Zhao_SOTA", "gb_enhanced", "slot0_r155", "hash_unbiased", "Zhao et al. (TCCN 2026 SOTA)"),
        ("Stack_4_RealTime_LLF", "gb_enhanced", "slot0_r155", "llf", "GB-Enhanced Aligned + LLF Bridge"),
        ("Stack_5_Proposed_Unified", "gb_enhanced", "balance4", "fedf", "Proposed Architecture (ABP + f-EDF)"),
    ]

    stack_study = {}
    for scen, dist in scenarios:
        scen_key = f"{scen}_{dist}"
        stack_study[scen_key] = {}
        print(f"\n>>> [Part 2] 端到端全协议栈基准横向决战: {scen.upper()} ({dist.upper()}) <<<")
        header = f"{'Integrated Architecture Stack':<38} | {'5G Decoded':<14} | {'E2E Success (Mean +- CI)':<25} | {'Rate (%)':<10}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))

        for stack_id, scheme, phase_mode, gw_policy, desc in full_stacks:
            succ_list, rate_list, n5g_list = [], [], []

            for seed in seeds:
                offered, n5g, arrivals, params = run_single_simulation(
                    scenario=scen,
                    distribution=dist,
                    num_subframes=subframes,
                    phi=0.75,
                    scheme=scheme,
                    phase_mode=phase_mode,
                    seed=seed,
                )
                res = replay_gateway_policy(params, arrivals, scheduler="aos_cqf", gw_policy=gw_policy)
                rate = (res["success"] / offered * 100.0) if offered > 0 else 0.0
                succ_list.append(res["success"])
                rate_list.append(rate)
                n5g_list.append(n5g)

            m_succ, h_succ = _ci95(succ_list)
            m_rate, h_rate = _ci95(rate_list)
            m_n5g, _ = _ci95(n5g_list)

            stack_study[scen_key][stack_id] = {
                "description": desc,
                "scheme_5g": scheme,
                "phase_mode": phase_mode,
                "gateway_policy": gw_policy,
                "5g_decoded_mean": round(m_n5g, 1),
                "e2e_success_mean": round(m_succ, 1),
                "e2e_success_ci95": round(h_succ, 1),
                "rate_pct_mean": round(m_rate, 2),
                "rate_pct_ci95": round(h_rate, 2),
            }

            succ_str = f"{m_succ:.1f} +- {h_succ:.1f}"
            rate_str = f"{m_rate:.2f}%"
            print(f"{desc:<38} | {m_n5g:<14.1f} | {succ_str:<25} | {rate_str:<10}")

    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "subframes": subframes,
        "seeds": seeds,
        "phi": 0.75,
        "gateway_study": gateway_study,
        "stack_study": stack_study,
    }

    out_path = ROOT / "artifacts/legacy_5g/logs" / "extended_comparative_study_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 85)
    print(f"全基准评测完成! 详细实验数据已落盘至: {out_path}")
    print("=" * 85)

    return output_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Extended Comparative Study")
    parser.add_argument("--subframes", type=int, default=100, help="Subframes per run (default: 100)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46], help="Random seeds (default: 42..46)")
    args = parser.parse_args()

    evaluate_comparative_study(subframes=args.subframes, seeds=args.seeds)
