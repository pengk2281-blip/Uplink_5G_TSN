"""Hierarchical SU resource action with a common causal fast EDF allocator."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_aggregate_resource_action_v1.json"


@dataclass(frozen=True)
class SuAggregateAction:
    n_rb: int
    g: int
    budgets: Tuple[int, int, int]


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _geometry_probe(
    action: SuAggregateAction,
    response_delay_ticks: int,
) -> K.SuSlowAction:
    return K.SuSlowAction(
        action.n_rb,
        action.g,
        response_delay_ticks,
        tuple((0, 0, 0) for _ in range(8)),
    )


def data_lane_capacity(
    action: SuAggregateAction,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
) -> int:
    return sum(
        K.lane_caps(_geometry_probe(action, response_delay_ticks), service_contract)
    )


def validate_action(
    action: SuAggregateAction,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
) -> None:
    resource = service_contract["resource_ledger"]
    response = service_contract["response_delay_coordinate"]
    if action.n_rb not in resource["cb_n_rb_options"] or action.g < 1:
        raise ValueError("invalid CB geometry")
    if action.g * action.n_rb > resource["controlled_rbs"]:
        raise ValueError("CB units exceed controlled bandwidth")
    if not response["minimum_ticks"] <= response_delay_ticks <= response["maximum_ticks"]:
        raise ValueError("response delay lies outside the registered exogenous coordinate")
    if len(action.budgets) != 3 or any(value < 0 for value in action.budgets):
        raise ValueError("P/E/R budgets must be three nonnegative integers")
    capacity = data_lane_capacity(action, response_delay_ticks, service_contract)
    if sum(action.budgets) != capacity:
        raise ValueError("aggregate P/E/R budgets must fully allocate geometric data lanes")
    scalar = (
        resource["cb_n_symbols"] * action.g * action.n_rb
        + resource["data_tb_prb_symbols"] * capacity
    )
    if scalar > resource["period_ul_prb_symbols"]:
        raise ValueError("aggregate action violates the SU PRB-symbol ledger")


def aggregate_action_count(service_contract: Dict[str, Any]) -> int:
    """Exact number of full-allocation slow resource actions."""

    resource = service_contract["resource_ledger"]
    response = service_contract["response_delay_coordinate"]["minimum_ticks"]
    total = 0
    for n_rb in resource["cb_n_rb_options"]:
        for g in range(1, resource["controlled_rbs"] // n_rb + 1):
            probe = SuAggregateAction(n_rb, g, (0, 0, 0))
            capacity = data_lane_capacity(probe, response, service_contract)
            total += math.comb(capacity + 2, 2)
    return total


def enumerate_actions(service_contract: Dict[str, Any]) -> Tuple[SuAggregateAction, ...]:
    resource = service_contract["resource_ledger"]
    response = service_contract["response_delay_coordinate"]["minimum_ticks"]
    actions: List[SuAggregateAction] = []
    for n_rb in resource["cb_n_rb_options"]:
        for g in range(1, resource["controlled_rbs"] // n_rb + 1):
            probe = SuAggregateAction(n_rb, g, (0, 0, 0))
            capacity = data_lane_capacity(probe, response, service_contract)
            for periodic in range(capacity + 1):
                for event in range(capacity - periodic + 1):
                    recovery = capacity - periodic - event
                    actions.append(
                        SuAggregateAction(n_rb, g, (periodic, event, recovery))
                    )
    return tuple(actions)


def _optimistic_event_access_feasible(
    state: K.MessageState,
    period: int,
    action: SuAggregateAction,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
    adapter: Dict[str, Any],
    phase_tick: int,
) -> bool:
    return K._optimistic_event_access_feasible(
        state,
        period,
        _geometry_probe(action, response_delay_ticks),
        service_contract,
        adapter,
        phase_tick,
    )


def _transmit(
    state: K.MessageState,
    fragment_index: int,
    fragment: K.BASE.FragmentState,
    category: int,
    period: int,
    window_index: int,
    window_start: int,
    window_end: int,
    outcomes: K.ExplicitOutcomes,
    adapter: Dict[str, Any],
    wireless_service: Dict[str, Any],
    data_log: List[Dict[str, Any]],
    reclaimed: bool = False,
) -> None:
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    attempt = fragment.attempts
    success = outcomes.tb_success(state.spec.message_id, fragment_index, attempt)
    fragment.attempts += 1
    fragment.tx_end_tick = window_end
    decode_tick = window_end + processing["decode"]
    if success:
        fragment.acked = True
        fragment.ack_tick = decode_tick
    elif fragment.attempts < wireless_service["max_attempts_per_tb"]:
        fragment.ready_tick = (
            decode_tick + processing["feedback"] + processing["ue_prepare"]
        )
    else:
        fragment.failed = True
    data_log.append(
        {
            "period": period,
            "window": window_index,
            "window_start_tick": window_start,
            "category": ("periodic_new", "event_data", "recovery")[category],
            "message_id": state.spec.message_id,
            "fragment": fragment_index,
            "attempt": attempt,
            "success": success,
            "tx_end_tick": window_end,
            "reclaimed": reclaimed,
        }
    )
    if all(item.acked for item in state.fragments):
        last_end = max(item.tx_end_tick or 0 for item in state.fragments)
        state.gateway_entry_tick = (
            last_end
            + processing["decode"]
            + processing["radio_to_gateway_forward"]
        )


def _run_radio_period(
    live: MutableMapping[str, K.MessageState],
    arriving: Sequence[K.MessageState],
    period: int,
    action: SuAggregateAction,
    outcomes: K.ExplicitOutcomes,
    response_delay_ticks: int,
    service_contract: Dict[str, Any],
    adapter: Dict[str, Any],
    wireless_contract: Dict[str, Any],
    access_log: List[Dict[str, Any]],
    data_log: List[Dict[str, Any]],
    phase_tick: int,
    reclaim_mode: str = "no_cross_category_reclaim",
) -> Tuple[str, ...]:
    validate_action(action, response_delay_ticks, service_contract)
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
        message_id for message_id, state in live.items() if state.gateway_entry_tick is not None
    }

    eligible = [
        state
        for state in live.values()
        if state.spec.kind == "event"
        and not state.reported
        and state.spec.generation_tick <= period_start
        and not K.BASE._radio_parent_inactive(state, period_start)
        and _optimistic_event_access_feasible(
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
    caps = K.lane_caps(_geometry_probe(action, response_delay_ticks), service_contract)
    for window_index, ((window_start, window_end), lanes) in enumerate(
        zip(K.period_windows(service_contract, period), caps)
    ):
        used: set[Tuple[str, int]] = set()
        for _ in range(lanes):
            choices: List[Tuple[K.MessageState, int, K.BASE.FragmentState, int]] = []
            for category in range(3):
                if remaining[category] == 0:
                    continue
                for state, fragment_index, fragment in K.BASE._candidate_fragments(
                    live, category, window_start
                ):
                    if (state.spec.message_id, fragment_index) not in used:
                        choices.append((state, fragment_index, fragment, category))
            reclaimed = False
            if not choices and reclaim_mode == "causal_work_conserving_reclaim":
                for category in range(3):
                    for state, fragment_index, fragment in K.BASE._candidate_fragments(
                        live, category, window_start
                    ):
                        if (state.spec.message_id, fragment_index) not in used:
                            choices.append(
                                (state, fragment_index, fragment, category)
                            )
                reclaimed = bool(choices)
            if not choices:
                break
            choices.sort(
                key=lambda item: (
                    item[0].spec.deadline_tick,
                    item[0].spec.generation_tick,
                    item[0].spec.message_id,
                    item[1],
                    item[3],
                )
            )
            state, fragment_index, fragment, category = choices[0]
            used.add((state.spec.message_id, fragment_index))
            if not reclaimed:
                remaining[category] -= 1
            _transmit(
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
    return tuple(
        sorted(
            message_id
            for message_id, state in live.items()
            if state.gateway_entry_tick is not None and message_id not in completed_before
        )
    )


def simulate_episode(
    specs: Sequence[K.MessageSpec],
    actions: Sequence[SuAggregateAction],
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
        validate_action(action, response_delay_ticks, service_contract)
    messages = {
        spec.message_id: K.BASE._new_state(spec, adapter) for spec in specs
    }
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
        _run_radio_period(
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
    records, deliveries = K.BASE.schedule_cqf(messages, adapter, phase_tick)
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    return K.SimulationResult(messages, records, tuple(access_log), tuple(data_log))


def preflight_summary(protocol: Dict[str, Any] | None = None) -> Dict[str, Any]:
    protocol = load_contract() if protocol is None else protocol
    service = K.load_contract()
    conservative = deepcopy(service)
    conservative["resource_ledger"]["implemented_s_residual_branch"] = (
        "conservative_cb_exclusive"
    )
    coexistence_count = aggregate_action_count(service)
    conservative_count = aggregate_action_count(conservative)
    coexistence_actions = enumerate_actions(service)
    conservative_actions = enumerate_actions(conservative)

    action = SuAggregateAction(1, 1, (1, 30, 0))
    specs = (
        K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1),
        K.MessageSpec("e", "emergency_stop", "event", 0, 30720, 20, 2),
    )
    outcomes = K.ExplicitOutcomes(
        access_units={("e", 0): 0},
        detections={("e", 0): True},
        data_success={("p", 0, 0): True, ("e", 0, 0): True},
    )
    result = simulate_episode(
        specs,
        (action,),
        outcomes,
        response_delay_ticks=2208,
        service_contract=service,
    )
    controls = {
        "aggregate_action_has_no_window_or_response_field": (
            tuple(SuAggregateAction.__dataclass_fields__) == ("n_rb", "g", "budgets")
        ),
        "exact_full_allocation_menu_is_materializable": (
            len(coexistence_actions) == coexistence_count
            and len(conservative_actions) == conservative_count
            and len(set(coexistence_actions)) == coexistence_count
            and len(set(conservative_actions)) == conservative_count
        ),
        "mixed_flow_fast_edf_respects_causal_windows": (
            [row["message_id"] for row in result.data_log] == ["p", "e"]
            and [row["window"] for row in result.data_log] == [0, 2]
            and result.timely_by_class()
            == {"A0": (1, 1), "emergency_stop": (1, 1)}
        ),
        "all_enumerated_actions_are_full_allocation": all(
            sum(item.budgets)
            == data_lane_capacity(item, 1, service)
            for item in coexistence_actions
        )
        and all(
            sum(item.budgets)
            == data_lane_capacity(item, 1, conservative)
            for item in conservative_actions
        ),
        "no_business_execution": all(
            value == 0 for value in protocol["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_SU_HIERARCHICAL_AGGREGATE_ACTION_PREFLIGHT__REQUIRE_CAUSAL_RUNTIME_AND_OPTIMIZER_PROTOCOL",
        "controls": controls,
        "aggregate_action_count": {
            "frequency_disjoint_coexistence": coexistence_count,
            "conservative_cb_exclusive": conservative_count,
        },
        "prior_window_quota_action_count": {
            "frequency_disjoint_coexistence": 40533757031250,
            "conservative_cb_exclusive": 4632429375000,
        },
        "interpretation": {
            "established": "Slow actions now configure aggregate P/E/R resource shares, while a common causal fast EDF maps them to the eight physical windows without exposing response timing as an action.",
            "not_established": "This is a successor hierarchical control abstraction, not an exact equivalence proof for every prior per-window quota calendar; causal runtime and fair optimizer closure remain outstanding.",
            "next_step": "Add one-period-lead causal stepping for aggregate actions, then freeze static search and challenger budgets on the exact aggregate menu.",
        },
        **protocol["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rendered = json.dumps(
        preflight_summary(load_contract(args.contract)), ensure_ascii=False, indent=2
    ) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
