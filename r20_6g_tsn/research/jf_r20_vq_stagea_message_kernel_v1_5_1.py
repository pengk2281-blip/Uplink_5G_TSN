"""Target-blind message-level service kernel for JF-R20-VQ Stage A v1.5.1.

The kernel implements the frozen access, P/E/R data, retry, reassembly and
CQF endpoint semantics for explicit actions and explicit exogenous outcomes.
It contains no policy, objective optimizer, training, or confirmation data.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research.jf_r20_vq_stagea_factorized_v1_1 import packing_outcome
from r20_6g_tsn.research.jf_r20_vq_stagea_message_kernel_contract_v1_5_1 import (
    load_contract as load_kernel_contract,
    validate_contract as validate_kernel_contract,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_preflight_v1_1 import (
    load_contract as load_adapter_contract,
    strict_next_boundary,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import (
    load_contract as load_service_contract,
    resource_feasible,
)


@dataclass(frozen=True)
class MessageSpec:
    message_id: str
    class_id: str
    kind: str
    generation_tick: int
    deadline_tick: int
    payload_bytes: int
    hop_count: int


@dataclass
class FragmentState:
    attempts: int = 0
    ready_tick: int = 0
    acked: bool = False
    failed: bool = False
    ack_tick: int | None = None
    tx_end_tick: int | None = None


@dataclass
class MessageState:
    spec: MessageSpec
    fragments: List[FragmentState]
    reported: bool = False
    report_ready_tick: int | None = None
    access_attempts: int = 0
    gateway_entry_tick: int | None = None
    delivery_tick: int | None = None


@dataclass(frozen=True)
class SlowAction:
    n_rb: int
    n_symbols: int
    g: int
    slot: int
    start_symbol: int
    response_delay_ticks: int
    quotas: Tuple[Tuple[int, int, int], Tuple[int, int, int]]


@dataclass(frozen=True)
class ExplicitOutcomes:
    access_units: Mapping[Tuple[str, int], int]
    detections: Mapping[Tuple[str, int], bool]
    data_success: Mapping[Tuple[str, int, int], bool]

    def access_unit(self, message_id: str, attempt: int, g: int) -> int:
        value = self.access_units[(message_id, attempt)]
        if not 0 <= value < g:
            raise ValueError("explicit access unit is outside the action's g")
        return value

    def detected(self, message_id: str, attempt: int) -> bool:
        return self.detections[(message_id, attempt)]

    def tb_success(self, message_id: str, fragment: int, attempt: int) -> bool:
        return self.data_success[(message_id, fragment, attempt)]


@dataclass(frozen=True)
class CqfServiceRecord:
    message_id: str
    hop_index: int
    service_boundary_tick: int
    completion_tick: int


@dataclass
class SimulationResult:
    messages: Dict[str, MessageState]
    cqf_records: Tuple[CqfServiceRecord, ...]
    access_log: Tuple[Dict[str, Any], ...]
    data_log: Tuple[Dict[str, Any], ...]

    def timely_by_class(self) -> Dict[str, Tuple[int, int]]:
        totals: MutableMapping[str, List[int]] = defaultdict(lambda: [0, 0])
        for state in self.messages.values():
            totals[state.spec.class_id][1] += 1
            if state.delivery_tick is not None and state.delivery_tick <= state.spec.deadline_tick:
                totals[state.spec.class_id][0] += 1
        return {key: (value[0], value[1]) for key, value in sorted(totals.items())}


def _new_state(spec: MessageSpec, adapter: Dict[str, Any]) -> MessageState:
    if spec.kind not in ("event", "periodic"):
        raise ValueError("message kind must be event or periodic")
    if spec.payload_bytes < 1 or spec.hop_count not in adapter["tsn_adapter"]["hop_count_classes"]:
        raise ValueError("invalid payload or hop count")
    if spec.deadline_tick < spec.generation_tick:
        raise ValueError("deadline precedes generation")
    fragment_bytes = adapter["resource_adapter"]["data_unit"]["useful_fragment_bytes"]
    fragment_count = math.ceil(spec.payload_bytes / fragment_bytes)
    prepare = adapter["time_adapter"]["retained_m0_processing_ticks"]["ue_prepare"]
    initial_ready = spec.generation_tick + prepare if spec.kind == "periodic" else 0
    return MessageState(
        spec=spec,
        fragments=[FragmentState(ready_tick=initial_ready) for _ in range(fragment_count)],
        reported=spec.kind == "periodic",
        report_ready_tick=spec.generation_tick if spec.kind == "periodic" else None,
    )


def validate_action(action: SlowAction, adapter: Dict[str, Any], service: Dict[str, Any]) -> None:
    if action.response_delay_ticks < 0:
        raise ValueError("response delay cannot be negative")
    outcome = packing_outcome(
        adapter,
        action.n_rb,
        action.n_symbols,
        action.g,
        action.slot,
        action.start_symbol,
    )
    if any(sum(quota) > lanes for quota, lanes in zip(action.quotas, outcome.data_lanes_after_cb)):
        raise ValueError("data quota exceeds geometry-preserved lanes")
    if not resource_feasible(service, outcome.scalar_cost, action.quotas):
        raise ValueError("action violates the shared resource ledger")


def _period_windows(adapter: Dict[str, Any], period: int) -> Tuple[Tuple[int, int], ...]:
    offset = period * adapter["time_adapter"]["ticks_per_ms"]
    return tuple(
        (offset + start, offset + end)
        for start, end in adapter["time_adapter"]["retained_data_windows_each_ms"]
    )


def _optimistic_event_access_feasible(
    state: MessageState,
    period: int,
    action: SlowAction,
    adapter: Dict[str, Any],
    phase_tick: int,
) -> bool:
    """Endpoint-feasibility filter using the registered physical four lanes."""

    ticks_per_ms = adapter["time_adapter"]["ticks_per_ms"]
    packing = packing_outcome(
        adapter,
        action.n_rb,
        action.n_symbols,
        action.g,
        action.slot,
        action.start_symbol,
    )
    ready = period * ticks_per_ms + packing.cb_end_tick + action.response_delay_ticks
    lanes = adapter["resource_adapter"]["data_lanes_per_window"]
    remaining = len(state.fragments)
    last_end = None
    horizon_periods = math.ceil((state.spec.deadline_tick + 1) / ticks_per_ms)
    for future_period in range(period, horizon_periods):
        for start, end in _period_windows(adapter, future_period):
            if start < ready:
                continue
            remaining -= lanes
            if remaining <= 0:
                last_end = end
                break
        if last_end is not None:
            break
    if last_end is None:
        return False
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    entry = last_end + processing["decode"] + processing["radio_to_gateway_forward"]
    tsn = adapter["tsn_adapter"]
    completion = (
        strict_next_boundary(entry, phase_tick, tsn["cycle_ticks"])
        + state.spec.hop_count * tsn["cycle_ticks"]
    )
    return completion <= state.spec.deadline_tick


def _candidate_fragments(
    messages: Mapping[str, MessageState], category: int, window_start: int
) -> List[Tuple[MessageState, int, FragmentState]]:
    candidates: List[Tuple[MessageState, int, FragmentState]] = []
    for state in messages.values():
        if state.spec.generation_tick > window_start or _radio_parent_inactive(
            state, window_start
        ):
            continue
        for fragment_index, fragment in enumerate(state.fragments):
            if fragment.acked or fragment.failed or fragment.ready_tick > window_start:
                continue
            if category == 0 and state.spec.kind == "periodic" and fragment.attempts == 0:
                candidates.append((state, fragment_index, fragment))
            elif (
                category == 1
                and state.spec.kind == "event"
                and state.reported
                and state.report_ready_tick is not None
                and state.report_ready_tick <= window_start
                and fragment.attempts == 0
            ):
                candidates.append((state, fragment_index, fragment))
            elif category == 2 and fragment.attempts == 1:
                candidates.append((state, fragment_index, fragment))
    candidates.sort(
        key=lambda item: (
            item[0].spec.deadline_tick,
            item[0].spec.generation_tick,
            item[0].spec.message_id,
            item[1],
        )
    )
    return candidates


def _radio_parent_inactive(state: MessageState, tick: int) -> bool:
    """Whether a message must no longer consume wireless service at ``tick``.

    A complete message has already left the radio stage.  A message whose
    endpoint deadline is at or before the next transmission instant cannot be
    delivered on time because decode, gateway forwarding, and CQF service are
    still outstanding.  Finally, one permanently failed fragment makes the
    all-fragment completion predicate impossible, so serving sibling fragments
    would only consume capacity without changing any registered endpoint.

    The message remains in the arrival denominator; this predicate only stops
    further radio allocation.
    """

    return (
        state.gateway_entry_tick is not None
        or state.spec.deadline_tick <= tick
        or any(fragment.failed for fragment in state.fragments)
    )


def _run_radio_period(
    live: MutableMapping[str, MessageState],
    arriving: Sequence[MessageState],
    period: int,
    action: SlowAction,
    outcomes: ExplicitOutcomes,
    adapter: Dict[str, Any],
    service: Dict[str, Any],
    access_log: List[Dict[str, Any]],
    data_log: List[Dict[str, Any]],
    phase_tick: int = 0,
) -> Tuple[str, ...]:
    validate_action(action, adapter, service)
    ticks_per_ms = adapter["time_adapter"]["ticks_per_ms"]
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    period_start = period * ticks_per_ms
    for state in arriving:
        live[state.spec.message_id] = state
    completed_before = {
        message_id for message_id, state in live.items() if state.gateway_entry_tick is not None
    }

    packing = packing_outcome(
        adapter,
        action.n_rb,
        action.n_symbols,
        action.g,
        action.slot,
        action.start_symbol,
    )
    cb_end = period_start + packing.cb_end_tick
    eligible = [
        state
        for state in live.values()
        if state.spec.kind == "event"
        and not state.reported
        and not _radio_parent_inactive(state, period_start)
        and _optimistic_event_access_feasible(
            state, period, action, adapter, phase_tick
        )
    ]
    assignments: Dict[str, int] = {}
    attempt_indices: Dict[str, int] = {}
    for state in eligible:
        attempt = state.access_attempts
        attempt_indices[state.spec.message_id] = attempt
        assignments[state.spec.message_id] = outcomes.access_unit(
            state.spec.message_id, attempt, action.g
        )
        state.access_attempts += 1
    occupancy = Counter(assignments.values())
    for state in eligible:
        message_id = state.spec.message_id
        attempt = attempt_indices[message_id]
        singleton = occupancy[assignments[message_id]] == 1
        detected = singleton and outcomes.detected(message_id, attempt)
        if detected:
            state.reported = True
            state.report_ready_tick = cb_end + action.response_delay_ticks
            for fragment in state.fragments:
                fragment.ready_tick = state.report_ready_tick
        access_log.append(
            {
                "period": period,
                "message_id": message_id,
                "attempt": attempt,
                "unit": assignments[message_id],
                "singleton": singleton,
                "detected": detected,
            }
        )

    for window_index, ((window_start, window_end), quotas) in enumerate(
        zip(_period_windows(adapter, period), action.quotas)
    ):
        used: set[Tuple[str, int]] = set()
        for category, quota in enumerate(quotas):
            candidates = [
                item
                for item in _candidate_fragments(live, category, window_start)
                if (item[0].spec.message_id, item[1]) not in used
            ]
            for state, fragment_index, fragment in candidates[:quota]:
                used.add((state.spec.message_id, fragment_index))
                attempt = fragment.attempts
                success = outcomes.tb_success(state.spec.message_id, fragment_index, attempt)
                fragment.attempts += 1
                fragment.tx_end_tick = window_end
                decode_tick = window_end + processing["decode"]
                if success:
                    fragment.acked = True
                    fragment.ack_tick = decode_tick
                elif fragment.attempts < service["wireless_service"]["max_attempts_per_tb"]:
                    fragment.ready_tick = (
                        decode_tick + processing["feedback"] + processing["ue_prepare"]
                    )
                else:
                    fragment.failed = True
                data_log.append(
                    {
                        "period": period,
                        "window": window_index,
                        "category": ("periodic_new", "event_data", "recovery")[category],
                        "message_id": state.spec.message_id,
                        "fragment": fragment_index,
                        "attempt": attempt,
                        "success": success,
                        "tx_end_tick": window_end,
                    }
                )
                if all(item.acked for item in state.fragments):
                    last_end = max(item.tx_end_tick or 0 for item in state.fragments)
                    state.gateway_entry_tick = (
                        last_end
                        + processing["decode"]
                        + processing["radio_to_gateway_forward"]
                    )
    return tuple(
        sorted(
            message_id
            for message_id, state in live.items()
            if state.gateway_entry_tick is not None and message_id not in completed_before
        )
    )


def _run_radio(
    specs: Sequence[MessageSpec],
    actions: Sequence[SlowAction],
    outcomes: ExplicitOutcomes,
    adapter: Dict[str, Any],
    service: Dict[str, Any],
    phase_tick: int = 0,
) -> Tuple[Dict[str, MessageState], Tuple[Dict[str, Any], ...], Tuple[Dict[str, Any], ...]]:
    ticks_per_ms = adapter["time_adapter"]["ticks_per_ms"]
    for action in actions:
        validate_action(action, adapter, service)
    messages = {spec.message_id: _new_state(spec, adapter) for spec in specs}
    if len(messages) != len(specs):
        raise ValueError("message ids must be unique")
    if any(spec.generation_tick % ticks_per_ms for spec in specs):
        raise ValueError("Stage A arrivals must lie on registered 1 ms boundaries")
    arrivals: MutableMapping[int, List[MessageState]] = defaultdict(list)
    for state in messages.values():
        arrivals[state.spec.generation_tick // ticks_per_ms].append(state)

    access_log: List[Dict[str, Any]] = []
    data_log: List[Dict[str, Any]] = []
    live: Dict[str, MessageState] = {}
    for period, action in enumerate(actions):
        _run_radio_period(
            live,
            arrivals.get(period, ()),
            period,
            action,
            outcomes,
            adapter,
            service,
            access_log,
            data_log,
            phase_tick,
        )
    return messages, tuple(access_log), tuple(data_log)


def schedule_cqf(
    messages: Mapping[str, MessageState], adapter: Dict[str, Any], phase_tick: int
) -> Tuple[Tuple[CqfServiceRecord, ...], Dict[str, int]]:
    tsn = adapter["tsn_adapter"]
    cycle = tsn["cycle_ticks"]
    if not 0 <= phase_tick < cycle:
        raise ValueError("phase must lie inside a CQF cycle")
    frame_cap = tsn["per_switch_frame_count_cap"]
    bit_cap = tsn["cycle_bit_budget"]
    max_hops = max(tsn["hop_count_classes"])
    ready: Dict[str, int] = {
        message_id: strict_next_boundary(state.gateway_entry_tick, phase_tick, cycle)
        for message_id, state in messages.items()
        if state.gateway_entry_tick is not None
    }
    records: List[CqfServiceRecord] = []
    alive = set(ready)
    for hop_index in range(max_hops):
        pending = {
            message_id
            for message_id in alive
            if messages[message_id].spec.hop_count > hop_index
        }
        if not pending:
            continue
        boundary = min(ready[message_id] for message_id in pending)
        while pending:
            candidates = sorted(
                (message_id for message_id in pending if ready[message_id] <= boundary),
                key=lambda message_id: (
                    messages[message_id].spec.deadline_tick,
                    messages[message_id].spec.generation_tick,
                    message_id,
                ),
            )
            hopeless = [
                message_id
                for message_id in candidates
                if boundary
                + (messages[message_id].spec.hop_count - hop_index) * cycle
                > messages[message_id].spec.deadline_tick
            ]
            for message_id in hopeless:
                pending.remove(message_id)
                alive.discard(message_id)
            candidates = [message_id for message_id in candidates if message_id not in hopeless]
            selected: List[str] = []
            used_bits = 0
            for message_id in candidates:
                wire_bits = 8 * (messages[message_id].spec.payload_bytes + 64)
                if wire_bits > bit_cap:
                    pending.remove(message_id)
                    alive.discard(message_id)
                    continue
                if len(selected) >= frame_cap or used_bits + wire_bits > bit_cap:
                    break
                selected.append(message_id)
                used_bits += wire_bits
            for message_id in selected:
                pending.remove(message_id)
                completion = boundary + cycle
                ready[message_id] = completion
                records.append(
                    CqfServiceRecord(message_id, hop_index, boundary, completion)
                )
            if pending:
                future = [ready[message_id] for message_id in pending if ready[message_id] > boundary]
                boundary = min(future) if not candidates and future else boundary + cycle
    deliveries = {
        message_id: ready[message_id]
        for message_id in alive
        if messages[message_id].spec.hop_count > 0
        and sum(record.message_id == message_id for record in records)
        == messages[message_id].spec.hop_count
    }
    return tuple(records), deliveries


def simulate_episode(
    specs: Sequence[MessageSpec],
    actions: Sequence[SlowAction],
    outcomes: ExplicitOutcomes,
    *,
    phase_tick: int = 0,
    adapter: Dict[str, Any] | None = None,
    service: Dict[str, Any] | None = None,
) -> SimulationResult:
    adapter = load_adapter_contract() if adapter is None else adapter
    service = load_service_contract() if service is None else service
    messages, access_log, data_log = _run_radio(
        specs, actions, outcomes, adapter, service, phase_tick
    )
    records, deliveries = schedule_cqf(messages, adapter, phase_tick)
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    return SimulationResult(messages, records, access_log, data_log)


def _reduced_action() -> SlowAction:
    return SlowAction(
        n_rb=1,
        n_symbols=1,
        g=2,
        slot=0,
        start_symbol=0,
        response_delay_ticks=1000,
        quotas=((0, 1, 0), (0, 1, 0)),
    )


def reduced_exact_distribution() -> Dict[int, float]:
    specs = tuple(
        MessageSpec(f"e{index}", "event", "event", 0, 61440, 31, 1)
        for index in range(2)
    )
    distribution: MutableMapping[int, float] = defaultdict(float)
    for assignments in itertools.product(range(2), repeat=2):
        for detections in itertools.product((False, True), repeat=2):
            for data in itertools.product((False, True), repeat=2):
                outcomes = ExplicitOutcomes(
                    access_units={(f"e{i}", 0): assignments[i] for i in range(2)},
                    detections={(f"e{i}", 0): detections[i] for i in range(2)},
                    data_success={(f"e{i}", 0, 0): data[i] for i in range(2)},
                )
                result = simulate_episode(specs, (_reduced_action(),), outcomes)
                delivered = sum(
                    state.delivery_tick is not None
                    and state.delivery_tick <= state.spec.deadline_tick
                    for state in result.messages.values()
                )
                distribution[delivered] += 1.0 / 64.0
    return dict(sorted(distribution.items()))


def reduced_two_period_exact_distribution() -> Dict[int, float]:
    """Exhaustive cross-period check with access and data recovery branches."""

    spec = MessageSpec("e", "event", "event", 0, 153600, 31, 1)
    action = SlowAction(
        n_rb=1,
        n_symbols=1,
        g=1,
        slot=0,
        start_symbol=0,
        response_delay_ticks=1000,
        quotas=((0, 1, 0), (0, 0, 1)),
    )
    distribution: MutableMapping[int, float] = defaultdict(float)
    for detections in itertools.product((False, True), repeat=2):
        for data in itertools.product((False, True), repeat=2):
            result = simulate_episode(
                (spec,),
                (action, action),
                ExplicitOutcomes(
                    access_units={("e", 0): 0, ("e", 1): 0},
                    detections={
                        ("e", 0): detections[0],
                        ("e", 1): detections[1],
                    },
                    data_success={
                        ("e", 0, 0): data[0],
                        ("e", 0, 1): data[1],
                    },
                ),
            )
            delivered = int(result.messages["e"].delivery_tick is not None)
            distribution[delivered] += 1.0 / 16.0
    return dict(sorted(distribution.items()))


def technical_controls() -> Dict[str, bool]:
    adapter = load_adapter_contract()

    periodic = MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1)
    retry_action = SlowAction(1, 1, 1, 0, 0, 1000, ((1, 0, 0), (0, 0, 1)))
    retry_outcomes = ExplicitOutcomes(
        access_units={},
        detections={},
        data_success={("p", 0, 0): False, ("p", 0, 1): True},
    )
    retry_result = simulate_episode((periodic,), (retry_action,), retry_outcomes)

    event = MessageSpec("e", "level", "event", 0, 153600, 31, 1)
    event_action = SlowAction(1, 1, 1, 0, 0, 1000, ((0, 1, 0), (0, 0, 0)))
    access_result = simulate_episode(
        (event,),
        (event_action, event_action),
        ExplicitOutcomes(
            access_units={("e", 0): 0, ("e", 1): 0},
            detections={("e", 0): False, ("e", 1): True},
            data_success={("e", 0, 0): True},
        ),
    )

    def gateway_state(message_id: str, entry: int, payload: int = 20, hops: int = 1):
        state = _new_state(
            MessageSpec(message_id, "technical", "event", 0, 100000, payload, hops),
            adapter,
        )
        state.gateway_entry_tick = entry
        return state

    before = gateway_state("before", 3839)
    on = gateway_state("on", 3840)
    _, boundary_deliveries = schedule_cqf(
        {"before": before, "on": on}, adapter, 0
    )
    pipeline = gateway_state("pipeline", 3839, hops=2)
    pipeline_records, pipeline_deliveries = schedule_cqf(
        {"pipeline": pipeline}, adapter, 0
    )
    small = {f"s{i}": gateway_state(f"s{i}", 1000) for i in range(4)}
    small_records, _ = schedule_cqf(small, adapter, 0)
    large = {
        f"l{i}": gateway_state(f"l{i}", 1000, payload=1000)
        for i in range(2)
    }
    large_records, _ = schedule_cqf(large, adapter, 0)
    phase_state = _new_state(
        MessageSpec("phase", "technical", "event", 0, 18000, 31, 1), adapter
    )

    controls = {
        "periodic_recovery_waits_for_feedback_and_prepare": (
            [row["window"] for row in retry_result.data_log] == [0, 1]
            and retry_result.messages["p"].delivery_tick == 30720
        ),
        "failed_access_retries_same_message_id": (
            access_result.messages["e"].access_attempts == 2
            and [row["detected"] for row in access_result.access_log]
            == [False, True]
        ),
        "external_gateway_boundary_is_strict": (
            boundary_deliveries == {"before": 7680, "on": 11520}
        ),
        "internal_pipeline_is_one_cycle_per_hop": (
            pipeline_deliveries["pipeline"] == 11520
            and [row.service_boundary_tick for row in pipeline_records]
            == [3840, 7680]
        ),
        "cqf_frame_cap_applies": (
            [row.service_boundary_tick for row in small_records].count(3840) == 3
            and [row.service_boundary_tick for row in small_records].count(7680) == 1
        ),
        "cqf_bit_cap_applies": (
            [row.service_boundary_tick for row in large_records] == [3840, 7680]
        ),
        "event_endpoint_filter_uses_registered_cqf_phase": (
            not _optimistic_event_access_feasible(
                phase_state, 0, event_action, adapter, phase_tick=0
            )
            and _optimistic_event_access_feasible(
                phase_state, 0, event_action, adapter, phase_tick=1920
            )
        ),
    }
    assert all(controls.values())
    return controls


def preflight_summary() -> Dict[str, Any]:
    validate_kernel_contract(load_kernel_contract())
    observed = reduced_exact_distribution()
    analytic = {0: 0.78125, 1: 0.1875, 2: 0.03125}
    maximum_error = max(abs(observed[key] - analytic[key]) for key in analytic)
    two_period_observed = reduced_two_period_exact_distribution()
    two_period_analytic = {0: 0.4375, 1: 0.5625}
    two_period_error = max(
        abs(two_period_observed[key] - two_period_analytic[key])
        for key in two_period_analytic
    )
    assert maximum_error <= 1e-12
    assert two_period_error <= 1e-12
    return {
        "status": "PASS_REDUCED_MESSAGE_SERVICE_PREFLIGHT__ALLOW_CAUSAL_RUNTIME_AND_ACTION_MENU_CLOSURE",
        "reduced_distribution": observed,
        "independent_analytic_distribution": analytic,
        "maximum_probability_error": maximum_error,
        "reduced_two_period_distribution": two_period_observed,
        "independent_two_period_analytic_distribution": two_period_analytic,
        "maximum_two_period_probability_error": two_period_error,
        "technical_controls": technical_controls(),
        "cqf_primary_semantics": (
            "strict external gateway injection; one CQF cycle per internal hop under uncongested pipeline"
        ),
        "formal_business_evaluation_authorized": False,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "optimizer_constructions": 0,
        "training_updates": 0,
        "confirmation_accesses": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    del argv
    print(json.dumps(preflight_summary(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
