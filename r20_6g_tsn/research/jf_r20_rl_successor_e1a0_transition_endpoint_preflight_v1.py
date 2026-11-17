"""Target-blind explicit-trajectory and ACK-CQF cost fixture for E1-A0.

The technical fixture contains no business objective, controller, optimizer or
training.  A direct message scan and an indexed implementation execute the same
multi-window CB attempts, timeout-based retries, EDF data service, ACK and CQF
semantics.  Full-length timing uses only the indexed implementation after exact
small-fixture equivalence has passed.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_preflight_v1 as S
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn" / "configs" / "jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn" / "artifacts" / "jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1" / "results.json"

Template = Tuple[int, ...]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_code(message_id: str, attempt: int, window_ordinal: int) -> int:
    # Stable FNV-1a plus a final avalanche avoids the periodic modulo pattern
    # produced by sequential technical message ids.  It is an outcome fixture,
    # not a sampled business random stream.
    value = 2166136261
    for byte in f"{message_id}|{attempt}|{window_ordinal}".encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x846CA68B) & 0xFFFFFFFF
    return value ^ (value >> 16)


class TechnicalOutcomes:
    def __init__(self, detection_probability: float):
        self.detection_threshold = round(detection_probability * 10000)

    def access_unit(self, message_id: str, attempt: int, window_ordinal: int, units: int) -> int:
        return stable_code(message_id, attempt, window_ordinal) % units

    def detected(self, message_id: str, attempt: int, window_ordinal: int) -> bool:
        return stable_code(message_id, attempt, window_ordinal + 37) % 10000 < self.detection_threshold


def technical_specs(periods: int, events_per_period: int, fixture: Mapping[str, Any]) -> Tuple[BASE.MessageSpec, ...]:
    repeat = 30720
    specs: List[BASE.MessageSpec] = []
    for class_id, period, phase in (("A0", 2, 0), ("A1", 2, 1), ("B0", 4, 0), ("B1", 4, 2)):
        for release in range(phase, periods, period):
            generation = release * repeat
            specs.append(BASE.MessageSpec(f"p:{class_id}:{release}", class_id, "periodic", generation, generation + repeat, 20, 1))
    deadlines = tuple(int(value) for value in fixture["event_deadline_periods"])
    hops = tuple(int(value) for value in fixture["event_hop_counts"])
    for period in range(periods):
        generation = period * repeat
        for index in range(events_per_period):
            deadline = deadlines[(period + index) % len(deadlines)]
            hop = hops[(2 * period + index) % len(hops)]
            specs.append(
                BASE.MessageSpec(
                    f"e:{period}:{index}",
                    f"E{deadline}",
                    "event",
                    generation,
                    generation + deadline * repeat,
                    int(fixture["event_payload_bytes"]),
                    hop,
                )
            )
    return tuple(specs)


def adapter_for(branch: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    service = deepcopy(K.load_contract())
    service["resource_ledger"]["implemented_s_residual_branch"] = branch
    return service, K.build_adapter(service)


def period_windows(parent: Mapping[str, Any], period: int) -> Tuple[Tuple[int, int, int], ...]:
    repeat = int(parent["time_grid"]["epoch_ticks"])
    base = S.repeated_windows(parent, 1)
    return tuple((period * repeat + start, period * repeat + end, index) for start, end, index in base)


def lane_caps(template: Template, n_rb: int, branch: str) -> Tuple[int, ...]:
    return S.lane_profile(template, n_rb, branch)


def inactive(state: BASE.MessageState, tick: int) -> bool:
    return state.gateway_entry_tick is not None or state.spec.deadline_tick <= tick or any(fragment.failed for fragment in state.fragments)


def state_signature(result: BASE.SimulationResult) -> Dict[str, Any]:
    return {
        "messages": {key: asdict(value) for key, value in sorted(result.messages.items())},
        "access_log": result.access_log,
        "data_log": result.data_log,
        "cqf_records": tuple(asdict(row) for row in result.cqf_records),
    }


def finish(messages: Dict[str, BASE.MessageState], access_log: List[Dict[str, Any]], data_log: List[Dict[str, Any]], adapter: Dict[str, Any], phase_tick: int, indexed: bool) -> BASE.SimulationResult:
    scheduler = F.schedule_cqf_indexed if indexed else BASE.schedule_cqf
    records, deliveries = scheduler(messages, adapter, phase_tick)
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    return BASE.SimulationResult(messages, records, tuple(access_log), tuple(data_log))


def _transmit(state: BASE.MessageState, window_end: int, period: int, window_index: int, adapter: Mapping[str, Any], data_log: List[Dict[str, Any]]) -> None:
    fragment = state.fragments[0]
    fragment.attempts += 1
    fragment.tx_end_tick = window_end
    decode = int(adapter["time_adapter"]["retained_m0_processing_ticks"]["decode"])
    fragment.acked = True
    fragment.ack_tick = window_end + decode
    state.gateway_entry_tick = window_end + decode + int(adapter["time_adapter"]["retained_m0_processing_ticks"]["radio_to_gateway_forward"])
    data_log.append({"period": period, "window": window_index, "message_id": state.spec.message_id, "tx_end_tick": window_end})


def simulate_direct(specs: Sequence[BASE.MessageSpec], template: Template, response_delay: int, branch: str, n_rb: int, outcomes: TechnicalOutcomes, periods: int, parent: Mapping[str, Any], phase_tick: int) -> BASE.SimulationResult:
    _, adapter = adapter_for(branch)
    messages = {spec.message_id: BASE._new_state(spec, adapter) for spec in specs}
    next_access = {spec.message_id: spec.generation_tick for spec in specs if spec.kind == "event"}
    access_log: List[Dict[str, Any]] = []
    data_log: List[Dict[str, Any]] = []
    caps = lane_caps(template, n_rb, branch)
    for period in range(periods):
        for start, end, index in period_windows(parent, period):
            units = template[index]
            if units:
                eligible = [
                    state for state in messages.values()
                    if state.spec.kind == "event" and not state.reported and not inactive(state, start)
                    and state.spec.generation_tick <= start and next_access[state.spec.message_id] <= start
                ]
                assignments = {
                    state.spec.message_id: outcomes.access_unit(state.spec.message_id, state.access_attempts, period * 8 + index, units)
                    for state in eligible
                }
                occupancy = Counter(assignments.values())
                for state in sorted(eligible, key=lambda item: item.spec.message_id):
                    message_id = state.spec.message_id
                    attempt = state.access_attempts
                    singleton = occupancy[assignments[message_id]] == 1
                    detected = singleton and outcomes.detected(message_id, attempt, period * 8 + index)
                    state.access_attempts += 1
                    if detected:
                        state.reported = True
                        state.report_ready_tick = end + response_delay
                        state.fragments[0].ready_tick = state.report_ready_tick
                    else:
                        next_access[message_id] = end + response_delay
                    access_log.append({"period": period, "window": index, "message_id": message_id, "attempt": attempt, "unit": assignments[message_id], "singleton": singleton, "detected": detected})
            candidates = [
                state for state in messages.values()
                if state.reported and not inactive(state, start) and state.spec.generation_tick <= start
                and not state.fragments[0].acked and state.fragments[0].ready_tick <= start
            ]
            candidates.sort(key=lambda state: (state.spec.deadline_tick, state.spec.generation_tick, state.spec.message_id))
            for state in candidates[: caps[index]]:
                _transmit(state, end, period, index, adapter, data_log)
    return finish(messages, access_log, data_log, adapter, phase_tick, indexed=False)


def simulate_indexed(specs: Sequence[BASE.MessageSpec], template: Template, response_delay: int, branch: str, n_rb: int, outcomes: TechnicalOutcomes, periods: int, parent: Mapping[str, Any], phase_tick: int) -> BASE.SimulationResult:
    _, adapter = adapter_for(branch)
    messages = {spec.message_id: BASE._new_state(spec, adapter) for spec in specs}
    arrivals: MutableMapping[int, List[BASE.MessageState]] = defaultdict(list)
    repeat = int(parent["time_grid"]["epoch_ticks"])
    for state in messages.values():
        arrivals[state.spec.generation_tick // repeat].append(state)
    future_access: List[Tuple[int, str]] = []
    ready_access: set[str] = set()
    future_data: List[Tuple[int, int, int, str]] = []
    ready_data: List[Tuple[int, int, str]] = []
    next_access: Dict[str, int] = {}
    access_log: List[Dict[str, Any]] = []
    data_log: List[Dict[str, Any]] = []
    caps = lane_caps(template, n_rb, branch)
    for period in range(periods):
        for state in arrivals.get(period, ()):
            if state.spec.kind == "event":
                next_access[state.spec.message_id] = state.spec.generation_tick
                heapq.heappush(future_access, (state.spec.generation_tick, state.spec.message_id))
            else:
                fragment = state.fragments[0]
                heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick, state.spec.generation_tick, state.spec.message_id))
        for start, end, index in period_windows(parent, period):
            while future_access and future_access[0][0] <= start:
                ready_tick, message_id = heapq.heappop(future_access)
                state = messages[message_id]
                if not state.reported and next_access.get(message_id) == ready_tick and not inactive(state, start):
                    ready_access.add(message_id)
            units = template[index]
            if units:
                eligible_ids = sorted(message_id for message_id in ready_access if not inactive(messages[message_id], start))
                # All active ready UEs attempt now; expired entries must also
                # leave this index or every later window rescans dead history.
                # Message objects/arrival denominators remain intact.
                ready_access.clear()
                assignments = {
                    message_id: outcomes.access_unit(message_id, messages[message_id].access_attempts, period * 8 + index, units)
                    for message_id in eligible_ids
                }
                occupancy = Counter(assignments.values())
                for message_id in eligible_ids:
                    state = messages[message_id]
                    attempt = state.access_attempts
                    singleton = occupancy[assignments[message_id]] == 1
                    detected = singleton and outcomes.detected(message_id, attempt, period * 8 + index)
                    state.access_attempts += 1
                    if detected:
                        state.reported = True
                        state.report_ready_tick = end + response_delay
                        state.fragments[0].ready_tick = state.report_ready_tick
                        heapq.heappush(future_data, (state.report_ready_tick, state.spec.deadline_tick, state.spec.generation_tick, message_id))
                    else:
                        next_access[message_id] = end + response_delay
                        heapq.heappush(future_access, (next_access[message_id], message_id))
                    access_log.append({"period": period, "window": index, "message_id": message_id, "attempt": attempt, "unit": assignments[message_id], "singleton": singleton, "detected": detected})
            while future_data and future_data[0][0] <= start:
                _, deadline, generation, message_id = heapq.heappop(future_data)
                state = messages[message_id]
                if not inactive(state, start) and state.fragments[0].ready_tick <= start and not state.fragments[0].acked:
                    heapq.heappush(ready_data, (deadline, generation, message_id))
            served = 0
            while ready_data and served < caps[index]:
                _, _, message_id = heapq.heappop(ready_data)
                state = messages[message_id]
                if inactive(state, start) or state.fragments[0].acked or state.fragments[0].ready_tick > start:
                    continue
                _transmit(state, end, period, index, adapter, data_log)
                served += 1
    return finish(messages, access_log, data_log, adapter, phase_tick, indexed=True)


def effect_counts(parent: Mapping[str, Any]) -> Dict[str, int]:
    templates = tuple(S.weak_compositions(int(parent["action"]["fixed_total_cb_units"]), int(parent["action"]["allocation_window_count"])))
    classes = S.response_equivalence_classes(dict(parent))
    access = {(template, S.retry_sequence(template, dict(parent), lower)) for template in templates for lower, _ in classes}
    combined = set()
    endpoint = set()
    for branch in parent["resource"]["branches"]:
        for template in templates:
            profile = S.lane_profile(template, 1, branch)
            endpoint.add((branch, profile))
            for lower, _ in classes:
                combined.add((template, S.retry_sequence(template, dict(parent), lower), branch, profile))
    return {
        "access_transition_signature_count": len(access),
        "resource_endpoint_signature_count_before_deadline": len(endpoint),
        "combined_action_response_resource_signature_count": len(combined),
    }


def run(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    started = time.perf_counter()
    config = load(config_path)
    parent_path = ROOT / config["parent_contract"]
    parent = load(parent_path)
    fixture = config["technical_fixture"]
    outcomes = TechnicalOutcomes(float(fixture["detection_probability"]))
    classes = S.response_equivalence_classes(parent)
    responses = tuple(classes[int(index)][0] for index in fixture["response_class_indices"])
    templates = tuple(tuple(int(value) for value in row) for row in fixture["templates"])
    phase = int(fixture["cqf_phase_tick"])
    n_rb = int(fixture["n_rb"])

    equivalence_rows: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []
    for horizon in fixture["direct_equivalence_arrival_periods"]:
        specs = technical_specs(int(horizon), int(fixture["direct_events_per_period"]), fixture)
        total_periods = int(horizon) + 5
        for template in templates[:2]:
            for response in (responses[0], responses[1]):
                for branch in fixture["resource_branches"]:
                    direct = simulate_direct(specs, template, response, branch, n_rb, outcomes, total_periods, parent, phase)
                    indexed = simulate_indexed(specs, template, response, branch, n_rb, outcomes, total_periods, parent, phase)
                    exact = state_signature(direct) == state_signature(indexed)
                    row = {"arrival_periods": horizon, "template": list(template), "response_delay_ticks": response, "branch": branch, "exact": exact, "message_count": len(specs)}
                    equivalence_rows.append(row)
                    if not exact:
                        mismatches.append(row)

    timing_rows: List[Dict[str, Any]] = []
    if not mismatches:
        horizon = int(fixture["full_length_arrival_periods"])
        periods = horizon + int(fixture["full_length_drain_periods"])
        for event_count in fixture["full_length_events_per_period"]:
            specs = technical_specs(horizon, int(event_count), fixture)
            periodic_count = sum(spec.kind == "periodic" for spec in specs)
            for template in templates:
                for response in responses:
                    for branch in fixture["resource_branches"]:
                        tick = time.perf_counter()
                        result = simulate_indexed(specs, template, response, branch, n_rb, outcomes, periods, parent, phase)
                        timing_rows.append({
                            "events_per_period": event_count,
                            "template": list(template), "response_delay_ticks": response, "branch": branch,
                            "message_count": len(specs), "periodic_message_count": periodic_count,
                            "elapsed_seconds": time.perf_counter() - tick,
                            "access_attempts": len(result.access_log), "data_transmissions": len(result.data_log), "cqf_records": len(result.cqf_records),
                        })

    counts = effect_counts(parent)
    worst = max((row["elapsed_seconds"] for row in timing_rows), default=None)
    safety = float(config["decision"]["runtime_safety_factor"])
    workload = counts["combined_action_response_resource_signature_count"] * len(parent["uncertainty"]["p_det_grid"]) * len(parent["traffic"]["event_deadline_ms"]) * 4
    projected = None if worst is None else worst * safety * workload
    if mismatches:
        decision = "STOP_TECHNICAL_TRANSITION_ENDPOINT_NOT_EXACT"
    else:
        # A fixed-outcome trajectory is not a probability integral or an
        # optimized oracle. Retry-only signatures fail the v2 endpoint witness.
        decision = "PASS_EXPLICIT_TRAJECTORY_FIXTURE__FULL_EXPECTATION_AND_CACHE_SUFFICIENCY_UNPROVED"
    controls = {
        "all_registered_equivalence_pairs_exact": not mismatches,
        "full_length_timing_only_after_equivalence": bool(timing_rows) == (not mismatches),
        "full_length_fixture_exercises_event_data_and_multihop_cqf": any(
            row["data_transmissions"] > row["periodic_message_count"]
            and row["cqf_records"] > row["data_transmissions"]
            for row in timing_rows
        ),
        "technical_fixture_not_formal_business_coordinate": True,
        "no_business_objective_controller_optimizer_or_training": all(config["execution_bounds"][key] == 0 for key in config["execution_bounds"]),
        "preflight_within_120_seconds": time.perf_counter() - started <= float(config["decision"]["preflight_wall_clock_cap_seconds"]),
    }
    result = {
        "protocol_id": config["id"],
        "decision": decision,
        "controls": controls,
        "equivalence": {"pair_count": len(equivalence_rows), "mismatch_count": len(mismatches), "rows": equivalence_rows},
        "full_length_timing": {"rows": timing_rows, "maximum_seconds": worst},
        "factorization": {
            **counts,
            "registered_branch_prb_detection_deadline_load_units": 11404800,
            "unvalidated_retry_only_signature_workload": workload,
            "safety_factor": safety,
            "unvalidated_workload_times_fixture_cost_seconds": projected,
            "formal_cap_seconds": config["decision"]["formal_wall_clock_cap_seconds"],
            "formal_runtime_estimate_seconds": None,
            "formal_execution_ready": False,
            "remaining_blocker": "retry-only keys omit report readiness; full stochastic state integration and oracle optimization are unimplemented",
        },
        "scope": config["execution_bounds"],
        "provenance": {"config_sha256": sha256(config_path), "parent_sha256": sha256(parent_path), "implementation_sha256": sha256(Path(__file__))},
        "wall_clock_seconds": time.perf_counter() - started,
    }
    if not all(controls.values()):
        result["decision"] = "INVALID_TECHNICAL_PREFLIGHT_CONTROL_FAILURE"
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.output.exists():
        raise FileExistsError("preserve existing evidence; specify a new output path")
    result = run(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "controls": result["controls"], "maximum_seconds": result["full_length_timing"]["maximum_seconds"], "factorization": result["factorization"], "wall_clock_seconds": result["wall_clock_seconds"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
