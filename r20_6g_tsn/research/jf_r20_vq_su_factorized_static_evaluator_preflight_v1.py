"""Exact indexed-evaluator preflight for the aggregate SU static baseline.

The successor changes only how eligible fragments are found.  It does not
change the frozen radio, retry, reclaim, gateway, or CQF semantics and it does
not evaluate a business objective or construct an optimizer.
"""

from __future__ import annotations

import argparse
import heapq
import json
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    ROOT / "configs" / "jf_r20_vq_su_factorized_static_evaluator_preflight_v1.json"
)

HeapEntry = Tuple[int, int, str, int, int, K.MessageState, K.BASE.FragmentState]


class RetryTechnicalOutcomes(C.TargetBlindTechnicalOutcomes):
    """Deterministic failures that exercise recovery without target feedback."""

    def tb_success(self, message_id: str, fragment: int, attempt: int) -> bool:
        stable = sum((index + 1) * ord(char) for index, char in enumerate(message_id))
        return attempt > 0 or (stable + fragment) % 3 != 0


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _service_contract(branch: str) -> Dict[str, Any]:
    service = deepcopy(K.load_contract())
    service["resource_ledger"]["implemented_s_residual_branch"] = branch
    return service


def _entry_is_current(entry: HeapEntry, category: int, tick: int) -> bool:
    _, _, _, fragment_index, _, state, fragment = entry
    if K.BASE._radio_parent_inactive(state, tick):
        return False
    if state.spec.generation_tick > tick or fragment.acked or fragment.failed:
        return False
    if fragment.ready_tick > tick or state.fragments[fragment_index] is not fragment:
        return False
    if category == 0:
        return state.spec.kind == "periodic" and fragment.attempts == 0
    if category == 1:
        return (
            state.spec.kind == "event"
            and state.reported
            and state.report_ready_tick is not None
            and state.report_ready_tick <= tick
            and fragment.attempts == 0
        )
    return category == 2 and fragment.attempts == 1


def _window_heaps(
    live: MutableMapping[str, K.MessageState], window_start: int
) -> List[List[HeapEntry]]:
    """Index every currently eligible fragment exactly once for this window."""

    heaps: List[List[HeapEntry]] = [[], [], []]
    for state in live.values():
        if state.spec.generation_tick > window_start or K.BASE._radio_parent_inactive(
            state, window_start
        ):
            continue
        for fragment_index, fragment in enumerate(state.fragments):
            if fragment.acked or fragment.failed or fragment.ready_tick > window_start:
                continue
            category: int | None = None
            if state.spec.kind == "periodic" and fragment.attempts == 0:
                category = 0
            elif (
                state.spec.kind == "event"
                and state.reported
                and state.report_ready_tick is not None
                and state.report_ready_tick <= window_start
                and fragment.attempts == 0
            ):
                category = 1
            elif fragment.attempts == 1:
                category = 2
            if category is None:
                continue
            heapq.heappush(
                heaps[category],
                (
                    state.spec.deadline_tick,
                    state.spec.generation_tick,
                    state.spec.message_id,
                    fragment_index,
                    category,
                    state,
                    fragment,
                ),
            )
    return heaps


def _peek_current(heap: List[HeapEntry], category: int, tick: int) -> HeapEntry | None:
    while heap and not _entry_is_current(heap[0], category, tick):
        heapq.heappop(heap)
    return heap[0] if heap else None


def _run_radio_period_indexed(
    live: MutableMapping[str, K.MessageState],
    arriving: Sequence[K.MessageState],
    period: int,
    action: A.SuAggregateAction,
    outcomes: K.ExplicitOutcomes,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
    adapter: Dict[str, Any],
    wireless_contract: Dict[str, Any],
    access_log: List[Dict[str, Any]],
    data_log: List[Dict[str, Any]],
    phase_tick: int,
    reclaim_mode: str,
) -> Tuple[str, ...]:
    A.validate_action(action, response_delay_ticks, service_contract)
    if reclaim_mode not in {
        "no_cross_category_reclaim",
        "causal_work_conserving_reclaim",
    }:
        raise ValueError("unknown aggregate-budget reclaim mode")
    period_start = period * service_contract["time_grid"]["su_repeat_ticks"]
    cb_end = period_start + service_contract["time_grid"]["cb_window"]["end_tick"]
    for state in arriving:
        live[state.spec.message_id] = state
    completed_before = {
        message_id
        for message_id, state in live.items()
        if state.gateway_entry_tick is not None
    }

    eligible = [
        state
        for state in live.values()
        if state.spec.kind == "event"
        and not state.reported
        and state.spec.generation_tick <= period_start
        and not K.BASE._radio_parent_inactive(state, period_start)
        and A._optimistic_event_access_feasible(
            state,
            period,
            action,
            response_delay_ticks,
            service_contract,
            adapter,
            phase_tick,
        )
    ]
    assignments: Dict[str, int] = {}
    attempts: Dict[str, int] = {}
    for state in eligible:
        attempt = state.access_attempts
        attempts[state.spec.message_id] = attempt
        assignments[state.spec.message_id] = outcomes.access_unit(
            state.spec.message_id, attempt, action.g
        )
        state.access_attempts += 1
    occupancy = Counter(assignments.values())
    for state in eligible:
        message_id = state.spec.message_id
        attempt = attempts[message_id]
        singleton = occupancy[assignments[message_id]] == 1
        detected = singleton and outcomes.detected(message_id, attempt)
        if detected:
            state.reported = True
            state.report_ready_tick = cb_end + response_delay_ticks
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
                "cb_end_tick": cb_end,
            }
        )

    remaining = list(action.budgets)
    caps = K.lane_caps(A._geometry_probe(action, response_delay_ticks), service_contract)
    for window_index, ((window_start, window_end), lanes) in enumerate(
        zip(K.period_windows(service_contract, period), caps)
    ):
        heaps = _window_heaps(live, window_start)
        for _ in range(lanes):
            permitted = [
                head
                for category in range(3)
                if remaining[category] > 0
                for head in [_peek_current(heaps[category], category, window_start)]
                if head is not None
            ]
            reclaimed = False
            if not permitted and reclaim_mode == "causal_work_conserving_reclaim":
                permitted = [
                    head
                    for category in range(3)
                    for head in [_peek_current(heaps[category], category, window_start)]
                    if head is not None
                ]
                reclaimed = bool(permitted)
            if not permitted:
                break
            selected = min(permitted)
            _, _, _, fragment_index, category, state, fragment = selected
            heapq.heappop(heaps[category])
            if not reclaimed:
                remaining[category] -= 1
            A._transmit(
                state,
                fragment_index,
                fragment,
                category,
                period,
                window_index,
                window_start,
                window_end,
                outcomes,
                adapter,
                wireless_contract["wireless_service"],
                data_log,
                reclaimed,
            )
    completed = tuple(
        sorted(
            message_id
            for message_id, state in live.items()
            if state.gateway_entry_tick is not None
            and message_id not in completed_before
        )
    )
    next_period_start = period_start + service_contract["time_grid"][
        "su_repeat_ticks"
    ]
    inactive = [
        message_id
        for message_id, state in live.items()
        if K.BASE._radio_parent_inactive(state, next_period_start)
    ]
    for message_id in inactive:
        del live[message_id]
    return completed


def schedule_cqf_indexed(
    messages: Dict[str, K.MessageState], adapter: Dict[str, Any], phase_tick: int
) -> Tuple[Tuple[K.BASE.CqfServiceRecord, ...], Dict[str, int]]:
    """Exact CQF semantics without the reference delivery-count quadratic scan."""

    tsn = adapter["tsn_adapter"]
    cycle = tsn["cycle_ticks"]
    if not 0 <= phase_tick < cycle:
        raise ValueError("phase must lie inside a CQF cycle")
    frame_cap = tsn["per_switch_frame_count_cap"]
    bit_cap = tsn["cycle_bit_budget"]
    max_hops = max(tsn["hop_count_classes"])
    ready: Dict[str, int] = {
        message_id: K.BASE.strict_next_boundary(
            state.gateway_entry_tick, phase_tick, cycle
        )
        for message_id, state in messages.items()
        if state.gateway_entry_tick is not None
    }
    records: List[K.BASE.CqfServiceRecord] = []
    serviced_hops: Counter[str] = Counter()
    alive = set(ready)
    for hop_index in range(max_hops):
        active = {
            message_id
            for message_id in alive
            if messages[message_id].spec.hop_count > hop_index
        }
        if not active:
            continue
        future = [(ready[message_id], message_id) for message_id in active]
        expiry = [
            (
                messages[message_id].spec.deadline_tick
                - (messages[message_id].spec.hop_count - hop_index) * cycle,
                message_id,
            )
            for message_id in active
        ]
        heapq.heapify(future)
        heapq.heapify(expiry)
        candidates: List[Tuple[int, int, str]] = []
        boundary = future[0][0]
        while active:
            while future and future[0][0] <= boundary:
                _, message_id = heapq.heappop(future)
                if message_id in active:
                    state = messages[message_id]
                    heapq.heappush(
                        candidates,
                        (
                            state.spec.deadline_tick,
                            state.spec.generation_tick,
                            message_id,
                        ),
                    )
            while expiry and expiry[0][0] < boundary:
                _, message_id = heapq.heappop(expiry)
                if message_id in active:
                    active.remove(message_id)
                    alive.discard(message_id)
            while candidates and candidates[0][2] not in active:
                heapq.heappop(candidates)
            had_candidates = bool(candidates)
            selected: List[str] = []
            used_bits = 0
            while candidates:
                while candidates and candidates[0][2] not in active:
                    heapq.heappop(candidates)
                if not candidates:
                    break
                message_id = candidates[0][2]
                wire_bits = 8 * (messages[message_id].spec.payload_bytes + 64)
                if wire_bits > bit_cap:
                    heapq.heappop(candidates)
                    active.remove(message_id)
                    alive.discard(message_id)
                    continue
                if len(selected) >= frame_cap or used_bits + wire_bits > bit_cap:
                    break
                heapq.heappop(candidates)
                active.remove(message_id)
                selected.append(message_id)
                used_bits += wire_bits
            for message_id in selected:
                completion = boundary + cycle
                ready[message_id] = completion
                records.append(
                    K.BASE.CqfServiceRecord(
                        message_id, hop_index, boundary, completion
                    )
                )
                serviced_hops[message_id] += 1
            if active:
                if had_candidates:
                    boundary += cycle
                else:
                    while future and future[0][1] not in active:
                        heapq.heappop(future)
                    if not future:
                        raise AssertionError("active CQF message has no future-ready entry")
                    boundary = future[0][0]
    deliveries = {
        message_id: ready[message_id]
        for message_id in alive
        if messages[message_id].spec.hop_count > 0
        and serviced_hops[message_id] == messages[message_id].spec.hop_count
    }
    return tuple(records), deliveries


def simulate_episode_indexed(
    specs: Sequence[K.MessageSpec],
    actions: Sequence[A.SuAggregateAction],
    outcomes: K.ExplicitOutcomes,
    *,
    response_delay_ticks: int,
    phase_tick: int = 0,
    service_contract: Dict[str, Any] | None = None,
    reclaim_mode: str = "no_cross_category_reclaim",
) -> K.SimulationResult:
    service_contract = K.load_contract() if service_contract is None else service_contract
    adapter = K.build_adapter(service_contract)
    wireless_contract = K.BASE.load_service_contract()
    for action in actions:
        A.validate_action(action, response_delay_ticks, service_contract)
    messages = {spec.message_id: K.BASE._new_state(spec, adapter) for spec in specs}
    if len(messages) != len(specs):
        raise ValueError("message ids must be unique")
    repeat = service_contract["time_grid"]["su_repeat_ticks"]
    if any(spec.generation_tick % repeat for spec in specs):
        raise ValueError("arrivals must lie on the registered 1 ms boundary")
    arrivals: MutableMapping[int, List[K.MessageState]] = defaultdict(list)
    for state in messages.values():
        arrivals[state.spec.generation_tick // repeat].append(state)
    live: Dict[str, K.MessageState] = {}
    access_log: List[Dict[str, Any]] = []
    data_log: List[Dict[str, Any]] = []
    for period, action in enumerate(actions):
        _run_radio_period_indexed(
            live,
            arrivals.get(period, ()),
            period,
            action,
            outcomes,
            response_delay_ticks,
            service_contract,
            adapter,
            wireless_contract,
            access_log,
            data_log,
            phase_tick,
            reclaim_mode,
        )
    records, deliveries = schedule_cqf_indexed(messages, adapter, phase_tick)
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    return K.SimulationResult(messages, records, tuple(access_log), tuple(data_log))


def _state_signature(result: K.SimulationResult) -> Dict[str, Any]:
    return {
        "messages": {
            key: {
                "reported": state.reported,
                "report_ready_tick": state.report_ready_tick,
                "access_attempts": state.access_attempts,
                "gateway_entry_tick": state.gateway_entry_tick,
                "delivery_tick": state.delivery_tick,
                "fragments": [asdict(fragment) for fragment in state.fragments],
            }
            for key, state in result.messages.items()
        },
        "access_log": result.access_log,
        "data_log": result.data_log,
        "cqf_records": tuple(asdict(record) for record in result.cqf_records),
        "timely_by_class": result.timely_by_class(),
    }


def _equivalence_suite(contract: Dict[str, Any]) -> Dict[str, Any]:
    mismatches: List[Dict[str, Any]] = []
    pairs = 0
    for branch in ("frequency_disjoint_coexistence", "conservative_cb_exclusive"):
        service = _service_contract(branch)
        menu = A.enumerate_actions(service)
        actions = C.evenly_spaced_actions(
            menu, contract["sampling"]["equivalence_actions_per_cell"]
        )
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            for outcome_name, outcomes in (
                ("all_success", C.TargetBlindTechnicalOutcomes()),
                ("retry", RetryTechnicalOutcomes()),
            ):
                for horizon in contract["technical_fixture"][
                    "equivalence_arrival_period_horizons"
                ]:
                    specs = C.technical_specs(horizon, contract["technical_fixture"])
                    periods = horizon + contract["technical_fixture"]["drain_periods"]
                    for action_index, action in enumerate(actions):
                        reference = A.simulate_episode(
                            specs,
                            (action,) * periods,
                            outcomes,
                            response_delay_ticks=2208,
                            service_contract=service,
                            reclaim_mode=reclaim_mode,
                        )
                        indexed = simulate_episode_indexed(
                            specs,
                            (action,) * periods,
                            outcomes,
                            response_delay_ticks=2208,
                            service_contract=service,
                            reclaim_mode=reclaim_mode,
                        )
                        pairs += 1
                        if _state_signature(reference) != _state_signature(indexed):
                            mismatches.append(
                                {
                                    "branch": branch,
                                    "reclaim_mode": reclaim_mode,
                                    "outcome": outcome_name,
                                    "horizon": horizon,
                                    "action_index": action_index,
                                    "action": asdict(action),
                                }
                            )
    return {"pairs": pairs, "mismatches": mismatches, "exact": not mismatches}


def _different_budget_pair(service: Dict[str, Any]) -> Tuple[A.SuAggregateAction, ...]:
    menu = A.enumerate_actions(service)
    groups: Dict[Tuple[Any, ...], List[A.SuAggregateAction]] = defaultdict(list)
    for action in menu:
        family = (
            action.g,
            K.lane_caps(A._geometry_probe(action, 2208), service),
        )
        groups[family].append(action)
    candidates: List[Tuple[int, int, A.SuAggregateAction, A.SuAggregateAction]] = []
    for (g, _), actions in groups.items():
        ordered = sorted(actions, key=lambda item: item.budgets)
        if ordered[0].budgets == ordered[-1].budgets:
            continue
        distance = sum(
            abs(left - right)
            for left, right in zip(ordered[0].budgets, ordered[-1].budgets)
        )
        candidates.append((g, distance, ordered[0], ordered[-1]))
    if not candidates:
        raise AssertionError("no same-access-family different-budget pair")
    _, _, left, right = max(candidates, key=lambda item: (item[0], item[1]))
    return left, right


def _access_invariance_suite(contract: Dict[str, Any]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    fixture = contract["technical_fixture"]
    specs = C.technical_specs(16, fixture)
    outcomes = RetryTechnicalOutcomes()
    periods = 16 + fixture["drain_periods"]
    for branch in ("frequency_disjoint_coexistence", "conservative_cb_exclusive"):
        service = _service_contract(branch)
        left_action, right_action = _different_budget_pair(service)
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            left = A.simulate_episode(
                specs,
                (left_action,) * periods,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            right = A.simulate_episode(
                specs,
                (right_action,) * periods,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            rows.append(
                {
                    "branch": branch,
                    "reclaim_mode": reclaim_mode,
                    "left_action": asdict(left_action),
                    "right_action": asdict(right_action),
                    "access_equal": left.access_log == right.access_log,
                    "data_equal": left.data_log == right.data_log,
                }
            )
    return {
        "pairs": len(rows),
        "all_access_equal": all(row["access_equal"] for row in rows),
        "at_least_one_data_difference": any(not row["data_equal"] for row in rows),
        "rows": rows,
    }


def _speed_suite(contract: Dict[str, Any]) -> Dict[str, Any]:
    cells: Dict[str, Any] = {}
    fixture = contract["technical_fixture"]
    for branch in ("frequency_disjoint_coexistence", "conservative_cb_exclusive"):
        service = _service_contract(branch)
        menu = A.enumerate_actions(service)
        actions = C.evenly_spaced_actions(
            menu, contract["sampling"]["speed_actions_per_cell"]
        )
        effect_classes = len({C.transition_effect_signature(action, service) for action in menu})
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            key = f"{branch}__{reclaim_mode}"
            warm_specs = C.technical_specs(
                fixture["speed_arrival_period_horizons"][0], fixture
            )
            warm_periods = fixture["speed_arrival_period_horizons"][0] + fixture[
                "drain_periods"
            ]
            for backend in (A.simulate_episode, simulate_episode_indexed):
                backend(
                    warm_specs,
                    (actions[0],) * warm_periods,
                    C.TargetBlindTechnicalOutcomes(),
                    response_delay_ticks=2208,
                    service_contract=service,
                    reclaim_mode=reclaim_mode,
                )
            rows: List[Dict[str, Any]] = []
            max_indexed_rate = 0.0
            for horizon in fixture["speed_arrival_period_horizons"]:
                specs = C.technical_specs(horizon, fixture)
                periods = horizon + fixture["drain_periods"]
                elapsed: Dict[str, float] = {}
                checksums: Dict[str, int] = {}
                for backend_name, backend in (
                    ("reference", A.simulate_episode),
                    ("indexed", simulate_episode_indexed),
                ):
                    checksum = 0
                    started = time.perf_counter()
                    for action in actions:
                        result = backend(
                            specs,
                            (action,) * periods,
                            C.TargetBlindTechnicalOutcomes(),
                            response_delay_ticks=2208,
                            service_contract=service,
                            reclaim_mode=reclaim_mode,
                        )
                        checksum += len(result.access_log) + len(result.data_log) + len(
                            result.cqf_records
                        )
                    elapsed[backend_name] = time.perf_counter() - started
                    checksums[backend_name] = checksum
                indexed_rate = elapsed["indexed"] / (len(actions) * periods)
                max_indexed_rate = max(max_indexed_rate, indexed_rate)
                rows.append(
                    {
                        "arrival_periods": horizon,
                        "total_periods": periods,
                        "reference_seconds": elapsed["reference"],
                        "indexed_seconds": elapsed["indexed"],
                        "speedup": elapsed["reference"] / elapsed["indexed"],
                        "checksums_equal": checksums["reference"] == checksums["indexed"],
                    }
                )
            projected = (
                max_indexed_rate
                * effect_classes
                * contract["decision"]["formal_periods"]
            )
            cells[key] = {
                "action_count": len(menu),
                "strict_effect_class_count": effect_classes,
                "rows": rows,
                "max_indexed_seconds_per_action_period": max_indexed_rate,
                "projected_single_tape_s0_seconds": projected,
                "within_cap": projected <= contract["decision"]["wall_clock_cap_seconds"],
            }
    return cells


def run_preflight(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    equivalence = _equivalence_suite(contract)
    access = _access_invariance_suite(contract)
    if not equivalence["exact"]:
        status = "STOP_INDEXED_EVALUATOR_NOT_EXACT__REPAIR_BEFORE_TIMING"
        speed: Dict[str, Any] = {}
    else:
        speed = _speed_suite(contract)
        if all(cell["within_cap"] for cell in speed.values()):
            status = "PASS_EXACT_INDEXED_EVALUATOR__ALLOW_FULL_LENGTH_COST_RECHECK"
        else:
            status = (
                "PASS_EXACT_INDEXED_EVALUATOR__COMPLETE_SCAN_OUTSIDE_CAP_"
                "USE_BOUNDED_STATIC"
            )
    controls = {
        "registered_equivalence_pair_count": equivalence["pairs"]
        == contract["execution_bounds"]["technical_equivalence_pairs"],
        "exact_trajectory_equivalence": equivalence["exact"],
        "registered_access_pair_count": access["pairs"]
        == contract["execution_bounds"]["technical_access_invariance_pairs"],
        "access_budget_invariance_observed": access["all_access_equal"],
        "access_check_is_nontrivial": access["at_least_one_data_difference"],
        "technical_fixture_only": contract["execution_bounds"]["business_traffic_samples"] == 0,
        "no_business_controller_or_training": all(
            contract["execution_bounds"][key] == 0
            for key in (
                "business_objectives_evaluated",
                "controllers_evaluated",
                "optimizer_constructions",
                "training_updates",
                "confirmation_accesses",
            )
        ),
    }
    return {
        "status": status,
        "controls": controls,
        "equivalence": equivalence,
        "access_invariance": access,
        "speed": speed,
        "decision": {
            "meaning": (
                "The indexed backend is exact on the registered suite and is cheap enough for a separate full-length target-blind cost recheck."
                if status.startswith("PASS_EXACT_INDEXED_EVALUATOR__ALLOW")
                else "The indexed backend is exact, but complete effect-class scanning remains outside the cap; use the separately frozen bounded strongest-found static protocol."
                if equivalence["exact"]
                else "The indexed backend changed a registered trajectory and cannot be timed or used until repaired."
            ),
            "not_a_scientific_result": "Equivalence and timing do not establish business value, Pareto shape, VQ usefulness, or RL necessity.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        run_preflight(load_contract(args.contract)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
