"""Causal-root repair of the fixed-ledger CB/data structural witness."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_joint_template_structural_witness_v1 as V1
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_joint_template_structural_witness_v1_1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_joint_template_structural_witness_v1_1/results.json"
JointAction = V1.JointAction


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contracts(config: Mapping[str, Any]):
    base_path = ROOT / config["base_contract"]
    return load(base_path), base_path


def specs(root: Mapping[str, Any], base: Mapping[str, Any], repair: Mapping[str, Any]):
    endpoint = base["time_and_endpoint"]
    payload = int(endpoint["payload_bytes"]); hops = int(endpoint["hop_count"])
    rows = [
        T.BASE.MessageSpec(f"0p:{class_id}", class_id, "periodic", 0,
                           int(endpoint["periodic_deadline_ticks"]), payload, hops)
        for class_id in root["periodic_messages"]
    ]
    for index in range(int(root["reported_event_backlog"])):
        rows.append(T.BASE.MessageSpec(
            f"r:{index:03d}", "E_reported", "event",
            int(repair["reported_backlog_generation_tick"]),
            int(repair["reported_backlog_deadline_tick"]), payload, hops))
    for index in range(int(base["shared_hidden_future"]["unreported_event_count"])):
        rows.append(T.BASE.MessageSpec(
            f"u:{index:03d}", "E_new", "event",
            int(repair["future_event_generation_tick"]),
            int(repair["future_event_deadline_tick"]), payload, hops))
    return tuple(rows)


def simulate(root: Mapping[str, Any], candidate: JointAction, base: Mapping[str, Any], repair: Mapping[str, Any]):
    parent = load(ROOT / base["time_and_endpoint"]["parent_contract"])
    _, adapter = T.adapter_for("frequency_disjoint_coexistence")
    rows = specs(root, base, repair)
    messages = {row.message_id: T.BASE._new_state(row, adapter) for row in rows}
    reported = {row.message_id for row in rows if row.class_id == "E_reported"}
    for message_id in reported:
        state = messages[message_id]
        state.reported = True
        state.report_ready_tick = int(repair["reported_backlog_ready_tick"])
        state.fragments[0].ready_tick = int(repair["reported_backlog_ready_tick"])

    future_access = [(row.generation_tick, row.message_id) for row in rows if row.class_id == "E_new"]
    heapq.heapify(future_access)
    next_access = {message_id: ready for ready, message_id in future_access}
    ready_access = set(); future_data = []; ready_data = []
    for state in messages.values():
        if state.spec.kind == "periodic" or state.spec.message_id in reported:
            fragment = state.fragments[0]
            heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick,
                                         state.spec.generation_tick, state.spec.message_id))
    continuation = (tuple(repair["common_continuation"]["q_cb"]),
                    tuple(repair["common_continuation"]["q_data"]))
    if not V1.legal(continuation, base):
        raise ValueError("common continuation violates the fixed ledger")
    response = int(base["time_and_endpoint"]["response_delay_ticks"])
    outcomes = T.TechnicalOutcomes(1.0)
    access_log = []; data_log = []
    for period in range(int(repair["horizon_epochs"])):
        cb, data = candidate if period == 0 else continuation
        for start, end, window in T.period_windows(parent, period):
            while future_access and future_access[0][0] <= start:
                ready_tick, message_id = heapq.heappop(future_access)
                state = messages[message_id]
                if not state.reported and next_access.get(message_id) == ready_tick and not T.inactive(state, start):
                    ready_access.add(message_id)
            units = cb[window]
            if units:
                eligible = sorted(mid for mid in ready_access if not T.inactive(messages[mid], start))
                ready_access.clear()
                assignments = {mid: outcomes.access_unit(mid, messages[mid].access_attempts,
                                                          period * 8 + window, units) for mid in eligible}
                occupancy = Counter(assignments.values())
                for mid in eligible:
                    state = messages[mid]; attempt = state.access_attempts
                    singleton = occupancy[assignments[mid]] == 1
                    detected = singleton and outcomes.detected(mid, attempt, period * 8 + window)
                    state.access_attempts += 1
                    if detected:
                        state.reported = True; state.report_ready_tick = end + response
                        state.fragments[0].ready_tick = state.report_ready_tick
                        heapq.heappush(future_data, (state.report_ready_tick, state.spec.deadline_tick,
                                                     state.spec.generation_tick, mid))
                    else:
                        next_access[mid] = end + response
                        heapq.heappush(future_access, (next_access[mid], mid))
                    access_log.append({"period": period, "window": window, "message_id": mid,
                                       "attempt": attempt, "unit": assignments[mid],
                                       "singleton": singleton, "detected": detected})
            while future_data and future_data[0][0] <= start:
                _, deadline, generation, message_id = heapq.heappop(future_data)
                state = messages[message_id]
                if not T.inactive(state, start) and not state.fragments[0].acked and state.fragments[0].ready_tick <= start:
                    heapq.heappush(ready_data, (deadline, generation, message_id))
            served = 0
            while ready_data and served < data[window]:
                _, _, message_id = heapq.heappop(ready_data)
                state = messages[message_id]
                if T.inactive(state, start) or state.fragments[0].acked or state.fragments[0].ready_tick > start:
                    continue
                T._transmit(state, end, period, window, adapter, data_log); served += 1
    return T.finish(messages, access_log, data_log, adapter,
                    int(base["time_and_endpoint"]["cqf_phase_tick"]), indexed=True)


def evaluate_root(root: Mapping[str, Any], actions: Sequence[JointAction], base: Mapping[str, Any], repair: Mapping[str, Any]):
    rows = []
    for action in actions:
        outcome = V1.business(simulate(root, action, base, repair))
        protected = all(outcome["periodic"][name]["timely"] == outcome["periodic"][name]["total"]
                        for name in ("A0", "B0"))
        rows.append((action, outcome, protected))
    feasible = [row for row in rows if row[2]]
    if not feasible:
        raise AssertionError("no periodic-protected action exists")
    best = max(row[1]["event_timely"] for row in feasible)
    optimal = tuple(row[0] for row in feasible if row[1]["event_timely"] == best)
    vectors = {V1.vector(row[1]) for row in rows}
    values = [row[1]["event_timely"] for row in rows]
    return {
        "id": root["id"],
        "public_observation": {"reported_event_backlog": root["reported_event_backlog"],
                               "periodic_messages": root["periodic_messages"],
                               "periodic_vq": root["periodic_vq"],
                               "observation_tick": int(repair["decision_tick"])},
        "causal_reported_backlog": all(row.generation_tick <= int(repair["reported_backlog_ready_tick"])
                                        and int(repair["reported_backlog_ready_tick"]) <= int(repair["decision_tick"])
                                        and row.deadline_tick > int(repair["action_effective_tick"])
                                        for row in specs(root, base, repair) if row.class_id == "E_reported"),
        "hidden_future_count_exposed": False,
        "joint_actions": len(rows), "protected_actions": len(feasible),
        "distinct_complete_business_vectors": len(vectors),
        "event_timely_range": [min(values), max(values)],
        "protected_best_event_timely": best, "optimal_action_count": len(optimal),
        "optimal_actions": optimal, "example_optimal": V1.action_record(optimal[0]),
    }


def run(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter(); config = load(config_path); base, base_path = contracts(config)
    actions = V1.joint_actions(base); repair = config["causal_timing"]
    roots = [evaluate_root(root, actions, base, repair) for root in base["public_roots"]]
    if time.perf_counter() - started > float(config["execution_bounds"]["wall_clock_seconds"]):
        raise TimeoutError("causal structural witness exceeded wall-clock cap")
    left, right = roots
    la = set(left.pop("optimal_actions")); ra = set(right.pop("optimal_actions"))
    lcb = {x[0] for x in la}; rcb = {x[0] for x in ra}; ld = {x[1] for x in la}; rd = {x[1] for x in ra}
    conflict = {"common_optimal_joint_actions": len(la & ra),
                "common_optimal_cb_projections": len(lcb & rcb),
                "common_optimal_data_projections": len(ld & rd),
                "joint_action_conflict": not bool(la & ra),
                "cb_projection_conflict": not bool(lcb & rcb),
                "data_projection_conflict": not bool(ld & rd)}
    gate = base["comparison_and_gate"]
    variation = all(root["distinct_complete_business_vectors"] >= int(gate["minimum_distinct_complete_business_vectors_per_root"])
                    for root in roots)
    causal = all(root["causal_reported_backlog"] for root in roots)
    passed = causal and variation and all(conflict[key] for key in
                                          ("joint_action_conflict", "cb_projection_conflict", "data_projection_conflict"))
    if passed:
        decision = "PASS_CAUSAL_JOINT_TEMPLATE_STRUCTURAL_WITNESS__ALLOW_BOUNDED_E1_PROTOCOL_ONLY"
    elif variation:
        decision = "PARTIAL_CAUSAL_ENDPOINT_ACTION_VALUE__NO_PUBLIC_STATE_JOINT_CONFLICT__KEEP_E1_CLOSED"
    else:
        decision = "STOP_NO_CAUSAL_COMPLETE_ENDPOINT_JOINT_TEMPLATE_STRUCTURE_WITNESS"
    return {"id": config["id"], "decision": decision,
            "superseded_result": "v1 invalidated for reported-backlog lead mismatch; its numeric output is retained only as failure-cost evidence",
            "scientific_scope": "causal deterministic reduced fixture only; no massive-population, stochastic-business, VQ-benefit, or RL-value claim",
            "template_counts": {"cb": len(V1.templates(base)[0]), "data": len(V1.templates(base)[1]), "legal_joint": len(actions)},
            "resource_invariants": {"fixed_cb_total": len({sum(x[0]) for x in actions}) == 1,
                                    "fixed_data_total": len({sum(x[1]) for x in actions}) == 1,
                                    "all_actions_legal": all(V1.legal(x, base) for x in actions),
                                    "common_continuation_legal": V1.legal((tuple(repair["common_continuation"]["q_cb"]), tuple(repair["common_continuation"]["q_data"])), base)},
            "roots": roots, "public_state_conflict": conflict,
            "gate": {"causal_roots": causal, "business_variation": variation, "passed": passed},
            "execution": {"wall_clock_seconds": time.perf_counter() - started, "traffic_samples": 0,
                          "training_updates": 0, "evaluation_or_confirmation_accesses": 0},
            "reproducibility": {"config": str(config_path.relative_to(ROOT)), "config_sha256": sha256(config_path),
                                "base_contract": str(base_path.relative_to(ROOT)), "base_contract_sha256": sha256(base_path),
                                "script": str(Path(__file__).resolve().relative_to(ROOT)),
                                "script_sha256": sha256(Path(__file__).resolve())}}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT); args = parser.parse_args()
    result = run(args.config.resolve()); args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "template_counts": result["template_counts"],
                      "conflict": result["public_state_conflict"], "seconds": result["execution"]["wall_clock_seconds"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
