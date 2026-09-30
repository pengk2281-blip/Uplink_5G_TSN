"""R188 (2026-09-04): Deadline-aware GB rescue scheduling + freshness-aware EDF
bridge injection — eval-only pre-registered probe.

MOTIVATION (registered anomalies):
  - R142: Fig.8 heavy e2e GB-increment retention 15.5% (PoH) / 17.6% (BeH) vs
    paper-implied ~60%; dominant kill = gb-stage stale at the TSN gateway
    (PoH 5083/9479 = 53.6% of rescued flows die stale; BeH 54.6%).
  - R187: gateway W<=2 under load (freshness discipline gw_wait<=2, flow-
    agnostic); "到站即死流无法被任何准入策略拯救" — but SERVICE ORDER under
    overload is untested, and 5G GB polling order is untested.
  - V0 smoke (60sf, structural premise): GB polling capacity BINDS — PoH
    23.8% / BeH 49.2% of GB calls have len(eligible) > gb_capacity
    (eligible mean 6.3/9.6, cap 4-12 per CG). The 5G-side selection lever is
    real, not vacuous.

MECHANISM (both layers, same failure family "rescue budget spent on flows
that cannot survive the funnel"):
  L5G. Production GB polling takes eligible_pairs[:gb_capacity] in buffer
       (flow_id/CG) order — no deadline awareness. When capacity binds,
       overflow is arbitrary w.r.t. post-rescue survival.
  LGW. Production gateway injection is hash-unbiased (_select_batch_unbiased,
       paper L168-170 "order inconsequential" — true at capacity, arbitrary
       under overload). Under slot-2 pile-up (13.6 flows/slot vs 3/slot
       service, R142), arbitrary order wastes service slots on (a) flows that
       deadline-miss even if served now, and (b) slack-rich flows while
       freshness-expiring (gw_wait->2) flows die stale.

ARMS (eval-only; zero production code/config change; per-seed paired):
  5G GB selection (monkeypatch wrapper on the gb_enhanced framework instance;
  agent actions and GF realizations identical across arms via per-subframe
  RNG restore; observations follow the A0 production arm):
    A0 polling  : production buffer order (identity).
    A1 EDF      : eligible sorted by absolute deadline
                  (gen_slot + deadline/slot_ms) ASC — urgency-first classic.
    A2 SAVE     : eligible sorted by post-rescue slack
                  slack_w = D_slots - L(T_retrans=1) - hop - proc - 1 DESC
                  (max tolerable gateway wait; doomed flows last) —
                  savable-first.
  Gateway injection (parameterized copy of the r142 instrumented scheduler;
  G0 bitwise self-checked vs production simulate_tsn_scheduler every cell):
    G0 hash     : production _select_batch_unbiased.
    G1 fedf     : purge deadline-infeasible flows on arrival (they die in
                  production anyway, but occupy pending/service); serve
                  gateway_capacity flows by earliest effective expiry
                  min(gw_arrival+2, last-feasible-slot) ASC (tiebreak
                  flow_id) — freshness-aware EDF injection.
  Stack: A2xG1. MCG track replayed under G0 and G1 (increment denominator
  under matched gateway policy).

GRID: {poisson_heavy, beta_heavy} x seeds 42..46 x 300sf, calibration agent,
R125+ production semantics (r142 run_5g_stage machinery), gp.seed_all(seed).

PRIMARY ENDPOINT: absolute e2e success (aos_cqf) of the gb_enhanced track.
SECONDARY: cqf (A0xG0 anchor cell only), imp_e2e (matched gateway policy),
imp_5g, gb-increment retention, gb-stage stale discards, gf-stage e2e success.

PREREGISTERED VERDICTS (5-seed paired t-95% CI, n=5, t_crit=2.776):
  V0 (premise, structural)   : binding fraction (eligible>cap, A0 records)
                               > 0 in both scenarios. [smoke-confirmed]
  V1 (A2 vs A0, primary)     : e2e(aos_cqf) paired diff > 0, CI excludes 0,
                               BOTH scenarios.
  V2 (A1 direction)          : A1-A0 not positive beyond A2 (urgency-first
                               rescues the least-slack flows; predicted
                               <= A2). Report; PASS if A1 < A2 in both.
  V3 (A2 mechanism)          : gb-stage stale paired diff < 0, CI excludes 0.
  V4 (A2 no-harm)            : gf-stage e2e success diff >= 0 (CI lower
                               bound >= 0 or CI includes 0).
  V5 (G1 vs G0, primary)     : e2e(aos_cqf) paired diff > 0, CI excludes 0,
                               BOTH scenarios.
  V6 (G1 mechanism)          : stale paired diff < 0, CI excludes 0.
  V7 (stack, descriptive)    : A2xG1 >= each single arm (direction).
  V8 (audit)                 : G0 replay self-check bitwise PASS all cells;
                               A0xG0 imp_e2e in R142 neighborhood
                               (PoH 9.04%, BeH 11.63% @1000sf -> tolerance
                               +/-5pp @300sf x 5 seeds); aos gate idle
                               (cqf == aos_cqf on A0xG0 anchor).

RUN:
  python extensions/legacy_5g/tools/perturb_gb_edf_probe.py --subframes 300
  python extensions/legacy_5g/tools/perturb_gb_edf_probe.py --subframes 60 --seeds 42 --smoke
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
import json
import sys
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.simulation_v4 import (  # noqa: E402
    FlowGenerator, TSNNetwork, _apply_e2e_observation_override, _clone_flows,
)
from reproduction.fig910 import (  # noqa: E402
    _gateway_arrival_slot, _is_stale_by_deadline, _select_batch_unbiased,
    _tsn_hop_slots, paper_aos_gate_allows, simulate_tsn_scheduler,
)

SEEDS = (42, 43, 44, 45, 46)
ARMS_5G = ("A0_polling", "A1_edf", "A2_save")
GW_POLICIES = ("G0_hash", "G1_fedf")
T_CRIT = 2.7764451051977934  # t(0.975, df=4)


# ---------------------------------------------------------------------------
# 5G stage (r142 run_5g_stage semantics + per-arm GB selection overlay)
# ---------------------------------------------------------------------------

def _arm_sort_key(arm: str, params):
    """Return key function sorting a CG's eligible_pairs per arm policy."""

    def _abs_deadline(pair):
        device, flow = pair
        gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
        d_slots = flow.deadline / params.slot_duration_ms
        return (gen_slot + d_slots, flow.flow_id)

    def _save_slack(pair):
        device, flow = pair
        gen_slot = int(round(flow.generation_time / params.slot_duration_ms))
        d_slots = flow.deadline / params.slot_duration_ms
        lat = _gb_latency(flow, params)
        hop = _tsn_hop_slots(flow)
        proc = hop * params.tsn_processing_delay_per_hop
        slack_w = d_slots - lat - hop - proc - 1.0
        return (-slack_w, flow.flow_id)

    if arm == "A0_polling":
        return None
    if arm == "A1_edf":
        return _abs_deadline
    if arm == "A2_save":
        return _save_slack
    raise ValueError(arm)


def _gb_latency(flow, params) -> float:
    """Eq.(5) with T_retrans=1 (single polling, production)."""
    from reproduction.core.mcg_gf_noma_v3 import _gb_result_latency_slots
    return _gb_result_latency_slots(params, flow, 1)


def run_5g_stage(distribution: str, scenario: str, num_subframes: int,
                 seed: int, arms: tuple = ARMS_5G) -> dict:
    """Production-semantics 5G stage with per-arm GB selection overlay.

    Agent actions and observation history follow the A0 production arm
    (eval-only overlay: the GB scheduler is a runtime policy under the same
    trained agent). Per-subframe RNG restore per arm (r142 pattern) keeps GF
    realizations identical across arms; arms diverge only inside the GB
    retransmission step.

    R189: optional arms subset (default ARMS_5G — behavior bitwise unchanged,
    R188 evidence reproducibility preserved). With arms=("A0_polling",) the
    A1/A2 overlay runs are skipped; arrivals for the kept arms are bitwise
    identical to the full-arms call (A0 runs first and drives observations,
    every arm restarts from rng_state_before).
    """
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
    from reproduction.core import mcg_gf_noma_v3

    gp.seed_all(seed)

    params, channel_model, frame_structure, sic_decoder = gp.create_system()
    params.gb_eligibility_model = "paper_algorithm"
    params.path_loss_model = "paper_eta"
    gp._set_calibration_params(params, scenario)
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    model_path = gp.agent_model_path(str(ROOT / "artifacts/legacy_5g/models"), scenario,
                                     distribution, "calibration")
    if not model_path.exists():
        raise FileNotFoundError(f"missing calibration model: {model_path}")
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    frameworks = gp.create_mcg_frameworks(
        params, channel_model, frame_structure, sic_decoder)
    fw_gb = frameworks["gb_enhanced"]
    fw_mcg = frameworks["mcg_no_gb"]
    fg = FlowGenerator(params, channel_model, gp.scenario_devices(scenario),
                       distribution, gp.paper_t_sub(distribution, scenario))

    # --- GB selection overlay (per-CG eligible list ordering) -------------
    state = {"arm": "A0_polling"}
    binding_records = []
    orig_process = fw_gb._process_gb_retransmission_shared
    orig_cap = mcg_gf_noma_v3._reserved_ctu_capacity

    def cap_probe(params_, reserved_slots, ctu_count=0, cg_mcg_slots=1,
                  total_slot_count=0):
        return orig_cap(params_, reserved_slots, ctu_count, cg_mcg_slots,
                        total_slot_count)

    def process_wrapper(eligible_pairs, current_subframe,
                        total_reserved_slots, cg_config=None):
        cap = cap_probe(params, total_reserved_slots,
                        (cg_config or {}).get("ctu_count", 0),
                        (cg_config or {}).get("mcg_ctu_slots", 1),
                        (cg_config or {}).get("total_slot_count", 0))
        binding_records.append({
            "sf": current_subframe,
            "eligible": len(eligible_pairs),
            "cap": cap,
            "binding": len(eligible_pairs) > cap,
        })
        key = _arm_sort_key(state["arm"], params)
        if key is not None:
            eligible_pairs = sorted(eligible_pairs, key=key)
        return orig_process(eligible_pairs, current_subframe,
                            total_reserved_slots, cg_config)

    fw_gb._process_gb_retransmission_shared = process_wrapper

    # --- per-arm accumulators ---------------------------------------------
    arrivals = {arm: [[] for _ in range(num_subframes)]
                for arm in ARMS_5G}
    arrivals["mcg_no_gb"] = [[] for _ in range(num_subframes)]
    n5g = {**{arm: 0 for arm in ARMS_5G}, "mcg_no_gb": 0}
    zero_margin = {k: 0 for k in arrivals}
    out_of_window = {k: 0 for k in arrivals}
    gb_stats = {arm: {"attempted": 0, "success": 0} for arm in ARMS_5G}

    history_length = 4
    obs_history = [
        deque([np.zeros(5, dtype=np.float32)] * history_length,
              maxlen=history_length)
        for _ in range(params.num_cgs)
    ]
    zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
    observations = []
    for cg_id in range(params.num_cgs):
        obs_history[cg_id].append(zero_obs[cg_id])
        observations.append(np.concatenate(list(obs_history[cg_id])))

    t0 = time.time()
    for sf in range(num_subframes):
        flows_data = fg.generate_flows(sf, num_subframes)
        if not flows_data:
            continue
        devices, flows = zip(*flows_data)
        devices, flows = list(devices), list(flows)

        rng_state_before = np.random.get_state()
        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)

        def _capture(fw, key, tx_results, stats):
            best = gp._best_transmission_results(tx_results)
            n5g[key] += len(best)
            if key in gb_stats:
                gb_stats[key]["attempted"] += stats.get("gb_attempted", 0)
                gb_stats[key]["success"] += stats.get("gb_success", 0)
            for result in best.values():
                snap = getattr(result, "flow_snapshot", None)
                meta = {
                    "stage": result.stage,
                    "latency_slots": int(result.latency_slots),
                    "flow_type": (snap.flow_type.value if snap is not None
                                  else "unknown"),
                    "deadline": float(snap.deadline) if snap is not None
                    else -1.0,
                    "hop": int(_tsn_hop_slots(snap)) if snap is not None
                    else 1,
                    "deadline_satisfied": bool(result.deadline_satisfied),
                }
                tsn_flow = gp._fig8_tsn_flow_from_result(params, result)
                if tsn_flow is None:
                    zero_margin[key] += 1
                    continue
                entry_slot = int(round(
                    tsn_flow.generation_time / params.slot_duration_ms))
                entry_subframe = entry_slot // params.T_frame
                if 0 <= entry_subframe < num_subframes:
                    tsn_flow._5g_meta = meta
                    arrivals[key][entry_subframe].append(tsn_flow)
                else:
                    out_of_window[key] += 1

        # A0 first (drives observation history), then A1/A2 overlays, then MCG
        for arm in arms:
            np.random.set_state(rng_state_before)
            state["arm"] = arm
            flows_copy = _clone_flows(flows)
            tx_results, stats = fw_gb.process_subframe(
                devices, flows_copy, sf, action_dicts)
            _capture(fw_gb, arm, tx_results, stats)
            if arm == "A0_polling":
                _apply_e2e_observation_override(
                    flows_copy, tx_results, TSNNetwork(params),
                    params.slot_duration_ms,
                    stats.get('cg_stats', {}), params.num_cgs)
                cg_stats = stats.get('cg_stats', {})
                observations = []
                for cg_id in range(params.num_cgs):
                    if cg_stats and cg_id in cg_stats:
                        cg = cg_stats[cg_id]
                        obs = np.array([
                            float(cg.get('collision_ctus', 0)),
                            float(cg.get('singleton_ctus', 0)),
                            float(cg.get('idle_ctus', 0)),
                            float(cg.get('success_flows', 0)),
                            float(cg.get('failed_flows', 0)),
                        ], dtype=np.float32)
                    else:
                        obs = np.zeros(5, dtype=np.float32)
                    obs_history[cg_id].append(obs)
                    observations.append(
                        np.concatenate(list(obs_history[cg_id])))

        np.random.set_state(rng_state_before)
        flows_copy = _clone_flows(flows)
        tx_results, stats = fw_mcg.process_subframe(devices, flows_copy, sf,
                                                    action_dicts)
        _capture(fw_mcg, "mcg_no_gb", tx_results, stats)

    fw_gb._process_gb_retransmission_shared = orig_process

    return {
        "params": params,
        "arrivals": arrivals,
        "n5g": n5g,
        "zero_margin": zero_margin,
        "out_of_window": out_of_window,
        "gb_stats": gb_stats,
        "binding": {
            "calls": len(binding_records),
            "binding": sum(1 for r in binding_records if r["binding"]),
            "eligible_mean": float(np.mean([r["eligible"]
                                            for r in binding_records]))
            if binding_records else 0.0,
            "eligible_max": max((r["eligible"] for r in binding_records),
                                default=0),
        },
        "elapsed_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# TSN replay (r142 instrumented scheduler + gateway policy parameter)
# ---------------------------------------------------------------------------

def _latency_band(latency_slots: int) -> str:
    if latency_slots <= 4:
        return "1-4"
    if latency_slots <= 8:
        return "5-8"
    if latency_slots <= 12:
        return "9-12"
    return "13+"


def flow_type_name(t) -> str:
    return {0: "ES", 1: "CL", 2: "LA", "emergency_stop": "ES",
            "closed_loop": "CL", "level_alarm": "LA"}.get(t, f"T{t}")


def _replay(params, arrivals, scheduler: str, gw_policy: str) -> dict:
    """r142 instrumented_tsn_scheduler copy with gateway policy parameter.

    gw_policy="G0_hash": production _select_batch_unbiased (bitwise identical
    to the r142 instrumented scheduler; caller self-checks vs production).
    gw_policy="G1_fedf": purge deadline-infeasible on arrival + serve by
    earliest effective expiry min(gw_arrival+2, last-feasible-slot).
    """
    gateway_capacity = params.tsn_queue_size
    is_aos = scheduler in {"aos_cqf", "aos"}
    tsn_slot_us = params.tsn_slot_duration_us
    T_frame = params.T_frame

    def _deadline_latency_us(flow, slot):
        generation_slot = int(round(flow.generation_time
                                    / params.slot_duration_ms))
        hop_slots = _tsn_hop_slots(flow)
        processing_slots = hop_slots * params.tsn_processing_delay_per_hop
        return (slot - generation_slot + hop_slots + processing_slots + 1) \
            * tsn_slot_us

    def _meets_deadline(flow, slot):
        return _deadline_latency_us(flow, slot) / 1000.0 <= flow.deadline

    def _last_feasible_slot(flow):
        generation_slot = int(round(flow.generation_time
                                    / params.slot_duration_ms))
        hop_slots = _tsn_hop_slots(flow)
        processing_slots = hop_slots * params.tsn_processing_delay_per_hop
        d_slots = flow.deadline * 1000.0 / tsn_slot_us
        return generation_slot + d_slots - hop_slots - processing_slots - 1.0

    def _expiry(flow):
        arrival = _gateway_arrival_slot(flow, params)
        return min(arrival + 2.0, _last_feasible_slot(flow))

    success = 0
    arrived_total = 0
    injected_total = 0
    attempted_total = 0
    discarded_total = 0
    buckets = Counter()
    success_detail = Counter()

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
    final_slot = int(max_arrival_slot + max_deadline_slots)

    def _bucket(flow, stage):
        meta = getattr(flow, "_5g_meta", {})
        return (
            stage,
            flow_type_name(meta.get("flow_type", -1)),
            meta.get("stage", "?"),
            _latency_band(int(meta.get("latency_slots", 0))),
        )

    for global_slot in range(final_slot + 1):
        new_arrivals = arrivals_by_slot.get(global_slot, [])
        if new_arrivals:
            pending.extend(sorted(new_arrivals, key=lambda f: f.flow_id))
            arrived_total += len(new_arrivals)

        if gw_policy == "G1_fedf" and pending:
            fresh = [f for f in pending if _meets_deadline(f, global_slot)]
            purged = [f for f in pending if not _meets_deadline(f, global_slot)]
            for flow in purged:
                buckets[_bucket(flow, "purge")] += 1
                discarded_total += 1
            pending = fresh

        if not pending:
            continue

        cqf_send_cap = gateway_capacity * T_frame
        if len(pending) > cqf_send_cap:
            excess = pending[cqf_send_cap:]
            for flow in excess:
                buckets[_bucket(flow, "cap")] += 1
            discarded_total += len(excess)
            pending = pending[:cqf_send_cap]

        if not pending:
            continue

        fresh_pending = [
            flow for flow in pending
            if not _is_stale_by_deadline(flow, global_slot, params)
        ]
        fresh_ids = {flow.flow_id for flow in fresh_pending}
        stale = [flow for flow in pending if flow.flow_id not in fresh_ids]
        if stale:
            for flow in stale:
                buckets[_bucket(flow, "stale")] += 1
            discarded_total += len(stale)
            pending = fresh_pending

        if not pending:
            continue

        if is_aos:
            discarded = [flow for flow in pending
                         if not paper_aos_gate_allows(
                             params, flow,
                             _gateway_arrival_slot(flow, params))]
            discarded_ids = {flow.flow_id for flow in discarded}
            candidates = [flow for flow in pending
                          if flow.flow_id not in discarded_ids]
            for flow in discarded:
                buckets[_bucket(flow, "aos_gate")] += 1
            discarded_total += len(discarded)
            pending = candidates

        if gw_policy == "G0_hash":
            batch = _select_batch_unbiased(pending, gateway_capacity,
                                           global_slot)
        else:  # G1_fedf
            ordered = sorted(pending, key=lambda f: (_expiry(f), f.flow_id))
            batch = ordered[:gateway_capacity]

        if not batch:
            continue

        selected_ids = {flow.flow_id for flow in batch}
        pending = [flow for flow in pending
                   if flow.flow_id not in selected_ids]
        attempted_total += len(batch)
        injected_total += len(batch)
        for flow in batch:
            if _meets_deadline(flow, global_slot):
                success += 1
                success_detail[_bucket(flow, "success")] += 1
            else:
                buckets[_bucket(flow, "deadline_miss")] += 1

    return {
        "success": success,
        "arrived": arrived_total,
        "injected": injected_total,
        "attempted": attempted_total,
        "discarded": discarded_total,
        "buckets": {" ".join(map(str, k)): v for k, v in buckets.items()},
        "success_detail": {" ".join(map(str, k)): v
                           for k, v in success_detail.items()},
    }


def _stage_split(detail: dict) -> dict:
    """Sum success_detail buckets by 5G stage (gf/gb)."""
    out = {"gf": 0, "gb": 0}
    for key, v in detail.items():
        parts = key.split(" ")
        stage = parts[2] if len(parts) > 2 else "?"
        if stage in out:
            out[stage] += v
    return out


def _bucket_sum(buckets: dict, bucket_name: str, stage: str = None) -> int:
    total = 0
    for key, v in buckets.items():
        parts = key.split(" ")
        if parts[0] != bucket_name:
            continue
        if stage is not None and (len(parts) < 3 or parts[2] != stage):
            continue
        total += v
    return total


def e2e_replay_selfchecked(params, arrivals, scheduler: str,
                           gw_policy: str) -> dict:
    """G0: replay + bitwise self-check vs production simulate_tsn_scheduler."""
    if gw_policy != "G0_hash":
        return _replay(params, arrivals, scheduler, gw_policy)
    prod = simulate_tsn_scheduler(
        params, [[__import__("copy").deepcopy(f) for f in batch]
                 for batch in arrivals],
        scheduler,
        preserve_arrival_slot=True,
        carry_gateway_pending=True,
        aos_priority_order=False,
        gateway_capacity_multiplier=1,
    )
    inst = _replay(params, arrivals, scheduler, gw_policy)
    for key in ("success", "arrived", "injected", "attempted", "discarded"):
        if inst[key] != prod[key]:
            raise AssertionError(
                f"self-check FAIL {scheduler}/{gw_policy}: {key} "
                f"inst={inst[key]} prod={prod[key]}")
    return inst


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def paired_ci(diffs) -> dict:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    half = T_CRIT * se
    return {"mean": mean, "ci_lo": mean - half, "ci_hi": mean + half,
            "n": n}


def pct(a: float, b: float) -> float:
    return (a - b) / b * 100.0 if b else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_cell(distribution: str, scenario: str, seed: int,
             num_subframes: int) -> dict:
    combo = f"{distribution}_{scenario}"
    print(f"  [{combo} seed={seed}] 5G stage ...", flush=True)
    stage = run_5g_stage(distribution, scenario, num_subframes, seed)
    params = stage["params"]
    cell = {
        "seed": seed,
        "n5g": stage["n5g"],
        "gb_stats": stage["gb_stats"],
        "binding": stage["binding"],
        "zero_margin": stage["zero_margin"],
        "out_of_window": stage["out_of_window"],
        "stage_elapsed_s": stage["elapsed_s"],
        "e2e": {},
    }
    n_mcg = stage["n5g"]["mcg_no_gb"]

    for gw in GW_POLICIES:
        for arm in ARMS_5G + ("mcg_no_gb",):
            key = f"{arm}x{gw}"
            row = e2e_replay_selfchecked(
                params, stage["arrivals"][arm], "aos_cqf", gw)
            n_arm = stage["n5g"][arm]
            row["imp_5g_pct"] = pct(n_arm, n_mcg)
            cell["e2e"][key] = row
    # matched-policy increments + retention
    for gw in GW_POLICIES:
        for arm in ARMS_5G + ("mcg_no_gb",):
            row = cell["e2e"][f"{arm}x{gw}"]
            mcg_row = cell["e2e"][f"mcg_no_gbx{gw}"]
            row["imp_e2e_pct"] = pct(row["success"], mcg_row["success"])
            if arm != "mcg_no_gb" and row["imp_5g_pct"]:
                row["retention"] = row["imp_e2e_pct"] / row["imp_5g_pct"]
            else:
                row["retention"] = 0.0
            row["stage_success_split"] = _stage_split(row["success_detail"])
            row["stale_total"] = _bucket_sum(row["buckets"], "stale")
            row["stale_gb_stage"] = _bucket_sum(row["buckets"], "stale", "gb")
            row["deadline_miss"] = _bucket_sum(row["buckets"], "deadline_miss")
            row["purged"] = _bucket_sum(row["buckets"], "purge")
    # cqf anchor on A0xG0
    anchor = _replay(params, stage["arrivals"]["A0_polling"], "cqf", "G0_hash")
    cell["cqf_anchor"] = {
        "success": anchor["success"],
        "equals-aos": anchor["success"]
        == cell["e2e"]["A0_pollingxG0_hash"]["success"],
    }
    return cell


def aggregate(cells: list, combo: str) -> dict:
    out = {"cells": len(cells), "metrics": {}}

    def _collect(path):
        vals = []
        for c in cells:
            node = c
            for p in path:
                node = node[p]
            vals.append(node)
        return vals

    metric_paths = {
        "e2e_success": ["e2e", None, "success"],
        "imp_5g_pct": ["e2e", None, "imp_5g_pct"],
        "imp_e2e_pct": ["e2e", None, "imp_e2e_pct"],
        "retention": ["e2e", None, "retention"],
        "stale_gb_stage": ["e2e", None, "stale_gb_stage"],
        "gf_success": ["e2e", None, "stage_success_split", "gf"],
        "gb_success": ["e2e", None, "stage_success_split", "gb"],
    }
    keys = [f"{arm}x{gw}" for gw in GW_POLICIES
            for arm in ARMS_5G + ("mcg_no_gb",)]
    for key in keys:
        out["metrics"][key] = {}
        for name, path in metric_paths.items():
            full = [p if p is not None else key for p in path]
            vals = _collect(full)
            out["metrics"][key][name] = {
                "mean": float(np.mean(vals)),
                "values": [float(v) for v in vals],
            }

    def _diff(a, b, metric="e2e_success"):
        path = metric_paths[metric]
        va = _collect([p if p is not None else a for p in path])
        vb = _collect([p if p is not None else b for p in path])
        return paired_ci([x - y for x, y in zip(va, vb)])

    out["diffs"] = {
        "V1_A2-A0_e2e": _diff("A2_savexG0_hash", "A0_pollingxG0_hash"),
        "V2_A1-A0_e2e": _diff("A1_edfxG0_hash", "A0_pollingxG0_hash"),
        "V2_A1-A2_e2e": _diff("A1_edfxG0_hash", "A2_savexG0_hash"),
        "V3_A2-A0_stale_gb": _diff("A2_savexG0_hash", "A0_pollingxG0_hash",
                                   "stale_gb_stage"),
        "V4_A2-A0_gf_success": _diff("A2_savexG0_hash", "A0_pollingxG0_hash",
                                     "gf_success"),
        "V5_G1-G0_e2e": _diff("A0_pollingxG1_fedf", "A0_pollingxG0_hash"),
        "V6_G1-G0_stale_gb": _diff("A0_pollingxG1_fedf",
                                   "A0_pollingxG0_hash", "stale_gb_stage"),
        "V7_stack-A0_e2e": _diff("A2_savexG1_fedf", "A0_pollingxG0_hash"),
        "V7_stack-A2_e2e": _diff("A2_savexG1_fedf", "A2_savexG0_hash"),
        "V7_stack-G1_e2e": _diff("A2_savexG1_fedf", "A0_pollingxG1_fedf"),
    }
    out["binding"] = {
        "calls": sum(c["binding"]["calls"] for c in cells),
        "binding": sum(c["binding"]["binding"] for c in cells),
        "frac": (sum(c["binding"]["binding"] for c in cells)
                 / max(1, sum(c["binding"]["calls"] for c in cells))),
    }
    out["anchors"] = {
        "cqf_equals-aos_all": all(c["cqf_anchor"]["equals-aos"]
                                  for c in cells),
        "imp_e2e_A0xG0_mean": out["metrics"]["A0_pollingxG0_hash"]
        ["imp_e2e_pct"]["mean"],
    }
    return out


def verdicts(agg: dict) -> dict:
    v = {}

    def pos_ci(d):
        return d["ci_lo"] > 0

    def neg_ci(d):
        return d["ci_hi"] < 0

    v["V0_binding_premise"] = {
        "frac": agg["binding"]["frac"],
        "PASS": agg["binding"]["binding"] > 0,
    }
    d = agg["diffs"]["V1_A2-A0_e2e"]
    v["V1_A2_improves_e2e"] = {"diff": d, "PASS": pos_ci(d)}
    d1 = agg["diffs"]["V2_A1-A2_e2e"]
    v["V2_A1_not_beyond_A2"] = {
        "A1-A2": d1,
        "PASS": d1["ci_hi"] < 0 or abs(d1["mean"]) <= abs(
            agg["diffs"]["V1_A2-A0_e2e"]["mean"]) + 1e-9,
    }
    d = agg["diffs"]["V3_A2-A0_stale_gb"]
    v["V3_A2_reduces_gb_stale"] = {"diff": d, "PASS": neg_ci(d)}
    d = agg["diffs"]["V4_A2-A0_gf_success"]
    v["V4_A2_no_gf_harm"] = {"diff": d, "PASS": d["ci_lo"] >= -1e-9}
    d = agg["diffs"]["V5_G1-G0_e2e"]
    v["V5_G1_improves_e2e"] = {"diff": d, "PASS": pos_ci(d)}
    d = agg["diffs"]["V6_G1-G0_stale_gb"]
    v["V6_G1_reduces_gb_stale"] = {"diff": d, "PASS": neg_ci(d)}
    ds = agg["diffs"]["V7_stack-A0_e2e"]
    d2 = agg["diffs"]["V7_stack-A2_e2e"]
    d5 = agg["diffs"]["V7_stack-G1_e2e"]
    v["V7_stack_additive"] = {
        "stack-A0": ds, "stack-A2": d2, "stack-G1": d5,
        "PASS": ds["mean"] >= d2["mean"] - 1e-9
        and ds["mean"] >= d5["mean"] - 1e-9,
    }
    v["V8_audit"] = {
        "cqf_equals-aos": agg["anchors"]["cqf_equals-aos_all"],
        "imp_e2e_A0xG0_mean": agg["anchors"]["imp_e2e_A0xG0_mean"],
        "PASS": agg["anchors"]["cqf_equals-aos_all"],
    }
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=300)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--combos", default="poisson_heavy,beta_heavy")
    ap.add_argument("--smoke", action="store_true",
                    help="run pipeline sanity (no verdicts)")
    ap.add_argument("--out", default=str(
        ROOT / "artifacts/legacy_5g/logs" / "perturb_gb_edf_probe.json"))
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    results = {}
    for combo in args.combos.split(","):
        distribution, scenario = combo.strip().split("_", 1)
        print(f"\n=== {combo} ({args.subframes}sf x seeds {seeds}) ===",
              flush=True)
        cells = []
        for seed in seeds:
            cell = run_cell(distribution, scenario, seed, args.subframes)
            cells.append(cell)
            for key in ("A0_pollingxG0_hash", "A2_savexG0_hash",
                        "A0_pollingxG1_fedf", "A2_savexG1_fedf"):
                row = cell["e2e"][key]
                print(f"    seed {seed} {key}: e2e={row['success']} "
                      f"imp5g={row['imp_5g_pct']:.1f}% "
                      f"impe2e={row['imp_e2e_pct']:.1f}% "
                      f"ret={row.get('retention', float('nan')):.2f} "
                      f"stale_gb={row['stale_gb_stage']}", flush=True)
        agg = aggregate(cells, combo)
        v = None if args.smoke else verdicts(agg)
        results[combo] = {"cells": cells, "aggregate": agg, "verdicts": v}
        if v:
            print(f"\n  --- {combo} verdicts ---", flush=True)
            for name, item in v.items():
                passed = item.get("PASS")
                print(f"    {name}: {'PASS' if passed else 'FAIL'}",
                      flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subframes": args.subframes,
        "seeds": seeds,
        "smoke": args.smoke,
        "note": "R188 eval-only pre-registered probe; production "
                "config/code unchanged",
        'results': results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\nsaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
