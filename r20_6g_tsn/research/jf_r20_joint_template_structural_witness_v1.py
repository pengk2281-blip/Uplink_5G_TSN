"""Deterministic full-endpoint structural witness for fixed-ledger CB/data templates."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_preflight_v1 as S
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_joint_template_structural_witness_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_joint_template_structural_witness_v1/results.json"

Template = Tuple[int, ...]
JointAction = Tuple[Template, Template]


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def templates(config: Mapping[str, Any]) -> Tuple[Tuple[Template, ...], Tuple[Template, ...]]:
    action = config["joint_action"]
    windows = int(config["time_and_endpoint"]["windows"])
    cb_total = int(action["fixed_total_cb_units"])
    data_total = int(action["fixed_total_data_opportunities"])
    maximum = int(action["maximum_data_opportunities_per_window"])
    cb = tuple(S.weak_compositions(cb_total, windows))
    missing = maximum * windows - data_total
    data = tuple(tuple(maximum - value for value in row) for row in S.weak_compositions(missing, windows))
    assert all(sum(row) == cb_total for row in cb)
    assert all(sum(row) == data_total and max(row) <= maximum for row in data)
    return cb, data


def legal(action: JointAction, config: Mapping[str, Any]) -> bool:
    cb, data = action
    spec = config["joint_action"]
    cb_cost = int(spec["cb_prbs_per_unit"]) * int(spec["cb_symbols_per_unit"])
    data_cost = int(spec["data_prbs_per_opportunity"]) * int(spec["data_symbols_per_opportunity"])
    window_budget = int(spec["window_prb_symbol_budget"])
    if any(cb_cost * q + data_cost * d > window_budget for q, d in zip(cb, data)):
        return False
    total = cb_cost * sum(cb) + data_cost * sum(data)
    return total <= int(spec["period_prb_symbol_budget"])


def joint_actions(config: Mapping[str, Any]) -> Tuple[JointAction, ...]:
    cb, data = templates(config)
    result = tuple((q, d) for q in cb for d in data if legal((q, d), config))
    if len(result) > int(config["execution_bounds"]["maximum_joint_actions"]):
        raise ValueError("joint action count exceeds the preregistered cap")
    return result


def _specs(root: Mapping[str, Any], config: Mapping[str, Any]):
    endpoint = config["time_and_endpoint"]
    deadline = int(endpoint["event_deadline_ticks"])
    p_deadline = int(endpoint["periodic_deadline_ticks"])
    payload = int(endpoint["payload_bytes"])
    hops = int(endpoint["hop_count"])
    specs = []
    for class_id in root["periodic_messages"]:
        specs.append(T.BASE.MessageSpec(f"0p:{class_id}", class_id, "periodic", 0, p_deadline, payload, hops))
    for index in range(int(root["reported_event_backlog"])):
        specs.append(T.BASE.MessageSpec(f"r:{index:03d}", "E_reported", "event", 0, deadline, payload, hops))
    for index in range(int(config["shared_hidden_future"]["unreported_event_count"])):
        specs.append(T.BASE.MessageSpec(f"u:{index:03d}", "E_new", "event", 0, deadline, payload, hops))
    return tuple(specs)


def simulate(root: Mapping[str, Any], action: JointAction, config: Mapping[str, Any]):
    cb, data = action
    parent = load(ROOT / config["time_and_endpoint"]["parent_contract"])
    _, adapter = T.adapter_for("frequency_disjoint_coexistence")
    specs = _specs(root, config)
    messages = {spec.message_id: T.BASE._new_state(spec, adapter) for spec in specs}
    reported_ids = {spec.message_id for spec in specs if spec.class_id == "E_reported"}
    for message_id in reported_ids:
        state = messages[message_id]
        state.reported = True
        state.report_ready_tick = 0
        state.fragments[0].ready_tick = 0

    future_access = [(0, spec.message_id) for spec in specs if spec.class_id == "E_new"]
    heapq.heapify(future_access)
    next_access = {message_id: 0 for _, message_id in future_access}
    ready_access = set()
    future_data = []
    ready_data = []
    for state in messages.values():
        if state.spec.kind == "periodic" or state.spec.message_id in reported_ids:
            fragment = state.fragments[0]
            heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick,
                                         state.spec.generation_tick, state.spec.message_id))

    response = int(config["time_and_endpoint"]["response_delay_ticks"])
    outcomes = T.TechnicalOutcomes(1.0)
    access_log = []
    data_log = []
    for start, end, window in T.period_windows(parent, 0):
        while future_access and future_access[0][0] <= start:
            ready_tick, message_id = heapq.heappop(future_access)
            state = messages[message_id]
            if not state.reported and next_access.get(message_id) == ready_tick and not T.inactive(state, start):
                ready_access.add(message_id)
        units = cb[window]
        if units:
            eligible = sorted(mid for mid in ready_access if not T.inactive(messages[mid], start))
            ready_access.clear()
            assignments = {
                mid: outcomes.access_unit(mid, messages[mid].access_attempts, window, units)
                for mid in eligible
            }
            occupancy = Counter(assignments.values())
            for mid in eligible:
                state = messages[mid]
                attempt = state.access_attempts
                singleton = occupancy[assignments[mid]] == 1
                detected = singleton and outcomes.detected(mid, attempt, window)
                state.access_attempts += 1
                if detected:
                    state.reported = True
                    state.report_ready_tick = end + response
                    state.fragments[0].ready_tick = state.report_ready_tick
                    heapq.heappush(future_data, (state.report_ready_tick, state.spec.deadline_tick,
                                                 state.spec.generation_tick, mid))
                else:
                    next_access[mid] = end + response
                    heapq.heappush(future_access, (next_access[mid], mid))
                access_log.append({"period": 0, "window": window, "message_id": mid,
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
            T._transmit(state, end, 0, window, adapter, data_log)
            served += 1

    return T.finish(messages, access_log, data_log, adapter,
                    int(config["time_and_endpoint"]["cqf_phase_tick"]), indexed=True)


def business(result) -> Dict[str, Any]:
    rows = result.timely_by_class()
    periodic = {name: rows.get(name, (0, 0)) for name in ("A0", "B0")}
    event_new = rows.get("E_new", (0, 0))
    event_reported = rows.get("E_reported", (0, 0))
    return {
        "event_timely": event_new[0] + event_reported[0],
        "event_total": event_new[1] + event_reported[1],
        "event_new_timely": event_new[0],
        "event_reported_timely": event_reported[0],
        "periodic": {name: {"timely": value[0], "total": value[1]} for name, value in periodic.items()},
    }


def vector(row: Mapping[str, Any]) -> Tuple[int, int, int, int]:
    return (int(row["event_timely"]), int(row["event_new_timely"]),
            int(row["periodic"]["A0"]["timely"]), int(row["periodic"]["B0"]["timely"]))


def action_record(action: JointAction) -> Dict[str, Any]:
    return {"q_cb": list(action[0]), "q_data": list(action[1])}


def evaluate_root(root: Mapping[str, Any], actions: Sequence[JointAction], config: Mapping[str, Any]):
    rows = []
    for action in actions:
        outcome = business(simulate(root, action, config))
        protected = all(outcome["periodic"][name]["timely"] == outcome["periodic"][name]["total"]
                        for name in ("A0", "B0"))
        rows.append((action, outcome, protected))
    feasible = [row for row in rows if row[2]]
    if not feasible:
        raise AssertionError("no periodic-protected action exists")
    best_event = max(row[1]["event_timely"] for row in feasible)
    optimal = tuple(row[0] for row in feasible if row[1]["event_timely"] == best_event)
    vectors = {vector(row[1]) for row in rows}
    all_event = [row[1]["event_timely"] for row in rows]
    return {
        "id": root["id"],
        "public_observation": {
            "reported_event_backlog": root["reported_event_backlog"],
            "periodic_messages": root["periodic_messages"],
            "periodic_vq": root["periodic_vq"],
        },
        "hidden_future_count_exposed": False,
        "joint_actions": len(rows),
        "protected_actions": len(feasible),
        "distinct_complete_business_vectors": len(vectors),
        "event_timely_range": [min(all_event), max(all_event)],
        "protected_best_event_timely": best_event,
        "optimal_action_count": len(optimal),
        "optimal_actions": optimal,
        "example_optimal": action_record(optimal[0]),
    }


def run(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter()
    config = load(config_path)
    actions = joint_actions(config)
    roots = [evaluate_root(root, actions, config) for root in config["public_roots"]]
    if time.perf_counter() - started > float(config["execution_bounds"]["wall_clock_seconds"]):
        raise TimeoutError("structural witness exceeded its preregistered wall-clock cap")

    left, right = roots
    left_actions = set(left.pop("optimal_actions"))
    right_actions = set(right.pop("optimal_actions"))
    left_cb = {action[0] for action in left_actions}; right_cb = {action[0] for action in right_actions}
    left_data = {action[1] for action in left_actions}; right_data = {action[1] for action in right_actions}
    conflict = {
        "common_optimal_joint_actions": len(left_actions & right_actions),
        "common_optimal_cb_projections": len(left_cb & right_cb),
        "common_optimal_data_projections": len(left_data & right_data),
        "joint_action_conflict": not bool(left_actions & right_actions),
        "cb_projection_conflict": not bool(left_cb & right_cb),
        "data_projection_conflict": not bool(left_data & right_data),
    }
    gate = config["comparison_and_gate"]
    variation = all(root["distinct_complete_business_vectors"] >= int(gate["minimum_distinct_complete_business_vectors_per_root"])
                    for root in roots)
    passed = variation and conflict["joint_action_conflict"] and conflict["cb_projection_conflict"] and conflict["data_projection_conflict"]
    if passed:
        decision = "PASS_JOINT_TEMPLATE_STRUCTURAL_WITNESS__ALLOW_BOUNDED_E1_PROTOCOL_ONLY"
    elif variation:
        decision = "PARTIAL_ENDPOINT_ACTION_VALUE__NO_PREREGISTERED_PUBLIC_STATE_JOINT_CONFLICT__KEEP_E1_CLOSED"
    else:
        decision = "STOP_NO_COMPLETE_ENDPOINT_JOINT_TEMPLATE_STRUCTURE_WITNESS"
    return {
        "id": config["id"],
        "decision": decision,
        "scientific_scope": "deterministic reduced structural fixture only; no massive-population, stochastic-business, VQ-benefit, or RL-value claim",
        "template_counts": {
            "cb": len(templates(config)[0]),
            "data": len(templates(config)[1]),
            "legal_joint": len(actions),
        },
        "resource_invariants": {
            "fixed_cb_total": len({sum(action[0]) for action in actions}) == 1,
            "fixed_data_total": len({sum(action[1]) for action in actions}) == 1,
            "all_actions_legal": all(legal(action, config) for action in actions),
        },
        "roots": roots,
        "public_state_conflict": conflict,
        "gate": {"business_variation": variation, "passed": passed},
        "execution": {
            "wall_clock_seconds": time.perf_counter() - started,
            "traffic_samples": 0,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
        "reproducibility": {
            "config": str(config_path.relative_to(ROOT)),
            "config_sha256": sha256(config_path),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "script_sha256": sha256(Path(__file__).resolve()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "template_counts": result["template_counts"],
                      "conflict": result["public_state_conflict"], "seconds": result["execution"]["wall_clock_seconds"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
