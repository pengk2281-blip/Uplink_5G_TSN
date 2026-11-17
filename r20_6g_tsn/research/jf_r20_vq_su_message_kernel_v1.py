"""Explicit-outcome SU successor of the frozen Stage-A v1.5.1 kernel.

This module changes only the radio calendar and resource ledger.  It reuses
the frozen message, retry, reassembly, and CQF semantics, and deliberately
contains no controller, optimizer, random error default, or training loop.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_service_adapter_v1.json"

MessageSpec = BASE.MessageSpec
MessageState = BASE.MessageState
ExplicitOutcomes = BASE.ExplicitOutcomes
SimulationResult = BASE.SimulationResult


@dataclass(frozen=True)
class SuSlowAction:
    n_rb: int
    g: int
    response_delay_ticks: int
    quotas: Tuple[Tuple[int, int, int], ...]


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_adapter(contract: Dict[str, Any]) -> Dict[str, Any]:
    """Reuse frozen non-calendar semantics without mutating their source."""

    adapter = deepcopy(BASE.load_adapter_contract())
    adapter["time_adapter"]["retained_data_windows_each_ms"] = [
        [row["start_tick"], row["end_tick"]]
        for row in contract["time_grid"]["data_windows"]
    ]
    adapter["resource_adapter"]["data_windows_per_ms"] = len(
        contract["time_grid"]["data_windows"]
    )
    adapter["resource_adapter"]["fully_data_occupied_prb_symbols_per_ms"] = (
        contract["resource_ledger"]["period_ul_prb_symbols"]
    )
    return adapter


def period_windows(contract: Dict[str, Any], period: int) -> Tuple[Tuple[int, int], ...]:
    offset = period * contract["time_grid"]["su_repeat_ticks"]
    return tuple(
        (offset + row["start_tick"], offset + row["end_tick"])
        for row in contract["time_grid"]["data_windows"]
    )


def lane_caps(action: SuSlowAction, contract: Dict[str, Any]) -> Tuple[int, ...]:
    resource = contract["resource_ledger"]
    residual_rbs = resource["controlled_rbs"] - action.g * action.n_rb
    if residual_rbs < 0:
        return tuple()
    branch = resource["implemented_s_residual_branch"]
    if branch == "frequency_disjoint_coexistence":
        s_lanes = residual_rbs // resource["data_lane_rbs"]
    elif branch == "conservative_cb_exclusive":
        s_lanes = 0
    else:
        raise ValueError("unknown S-residual resource branch")
    return (
        s_lanes,
        *(
            resource["u_pair_lanes"]
            for _ in range(len(contract["time_grid"]["data_windows"]) - 1)
        ),
    )


def scalar_cost(action: SuSlowAction, contract: Dict[str, Any]) -> int:
    resource = contract["resource_ledger"]
    return (
        resource["cb_n_symbols"] * action.g * action.n_rb
        + resource["data_tb_prb_symbols"]
        * sum(value for quota in action.quotas for value in quota)
    )


def validate_action(action: SuSlowAction, contract: Dict[str, Any]) -> None:
    resource = contract["resource_ledger"]
    response = contract["response_delay_coordinate"]
    if action.n_rb not in resource["cb_n_rb_options"] or action.g < 1:
        raise ValueError("invalid CB geometry")
    if not response["minimum_ticks"] <= action.response_delay_ticks <= response["maximum_ticks"]:
        raise ValueError("response delay is outside the registered sensitivity coordinate")
    if len(action.quotas) != len(contract["time_grid"]["data_windows"]):
        raise ValueError("one quota triple is required for every SU data window")
    if any(value < 0 for quota in action.quotas for value in quota):
        raise ValueError("quota cannot be negative")
    caps = lane_caps(action, contract)
    if not caps or any(sum(quota) > cap for quota, cap in zip(action.quotas, caps)):
        raise ValueError("quota exceeds the window's geometry-preserved lanes")
    if scalar_cost(action, contract) > resource["period_ul_prb_symbols"]:
        raise ValueError("action violates the SU UL PRB-symbol ledger")


def response_equivalence_classes(contract: Dict[str, Any]) -> Tuple[Dict[str, int | None], ...]:
    """Finite exact classes induced by changes in the first eligible window."""

    response = contract["response_delay_coordinate"]
    cb_end = contract["time_grid"]["cb_window"]["end_tick"]
    maximum = response["maximum_ticks"]
    repeat = contract["time_grid"]["su_repeat_ticks"]
    probe_action = SuSlowAction(1, 1, 1, tuple((0, 0, 0) for _ in range(8)))
    caps = lane_caps(probe_action, contract)
    starts: List[int] = []
    period = 0
    while period * repeat - cb_end <= maximum + repeat:
        starts.extend(
            start
            for (start, _), lanes in zip(period_windows(contract, period), caps)
            if lanes > 0
        )
        period += 1
    eligible_delays = sorted({start - cb_end for start in starts if start - cb_end >= 1})
    classes: List[Dict[str, int | None]] = []
    lower = response["minimum_ticks"]
    for delay in eligible_delays:
        if delay < lower:
            continue
        upper = min(delay, maximum)
        classes.append(
            {
                "minimum_delay_ticks": lower,
                "maximum_delay_ticks": upper,
                "first_eligible_window_start_tick": cb_end + delay,
            }
        )
        lower = upper + 1
        if lower > maximum:
            break
    if lower <= maximum:
        raise AssertionError("response horizon does not include its next eligible window")
    return tuple(classes)


def maximum_feasible_response_delay(
    deadline_ticks: int,
    hops: int,
    contract: Dict[str, Any],
    *,
    phase_tick: int = 0,
) -> int | None:
    """Optimistic one-TB threshold on the implemented non-overlapping grid."""

    adapter = build_adapter(contract)
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    cycle = adapter["tsn_adapter"]["cycle_ticks"]
    cb_end = contract["time_grid"]["cb_window"]["end_tick"]
    maximum = contract["response_delay_coordinate"]["maximum_ticks"]
    repeat = contract["time_grid"]["su_repeat_ticks"]
    latest: int | None = None
    probe_action = SuSlowAction(1, 1, 1, tuple((0, 0, 0) for _ in range(8)))
    caps = lane_caps(probe_action, contract)
    for period in range(math.ceil((deadline_ticks + 1) / repeat)):
        for (start, end), lanes in zip(period_windows(contract, period), caps):
            if lanes == 0:
                continue
            delay = start - cb_end
            if not 1 <= delay <= maximum:
                continue
            entry = end + processing["decode"] + processing["radio_to_gateway_forward"]
            delivery = BASE.strict_next_boundary(entry, phase_tick, cycle) + hops * cycle
            if delivery <= deadline_ticks:
                latest = delay
    return latest


def _optimistic_event_access_feasible(
    state: MessageState,
    period: int,
    action: SuSlowAction,
    contract: Dict[str, Any],
    adapter: Dict[str, Any],
    phase_tick: int,
) -> bool:
    period_start = period * contract["time_grid"]["su_repeat_ticks"]
    cb_end = period_start + contract["time_grid"]["cb_window"]["end_tick"]
    ready = cb_end + action.response_delay_ticks
    remaining = len(state.fragments)
    last_end: int | None = None
    horizon_periods = math.ceil(
        (state.spec.deadline_tick + 1) / contract["time_grid"]["su_repeat_ticks"]
    )
    for future_period in range(period, horizon_periods):
        future_action = action if future_period == period else SuSlowAction(
            action.n_rb, action.g, action.response_delay_ticks, action.quotas
        )
        for (start, end), lanes in zip(
            period_windows(contract, future_period), lane_caps(future_action, contract)
        ):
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
        BASE.strict_next_boundary(entry, phase_tick, tsn["cycle_ticks"])
        + state.spec.hop_count * tsn["cycle_ticks"]
    )
    return completion <= state.spec.deadline_tick


def _run_radio_period(
    live: MutableMapping[str, MessageState],
    arriving: Sequence[MessageState],
    period: int,
    action: SuSlowAction,
    outcomes: ExplicitOutcomes,
    contract: Dict[str, Any],
    adapter: Dict[str, Any],
    service: Dict[str, Any],
    access_log: List[Dict[str, Any]],
    data_log: List[Dict[str, Any]],
    phase_tick: int,
) -> Tuple[str, ...]:
    validate_action(action, contract)
    period_start = period * contract["time_grid"]["su_repeat_ticks"]
    cb_end = period_start + contract["time_grid"]["cb_window"]["end_tick"]
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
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
        and not BASE._radio_parent_inactive(state, period_start)
        and _optimistic_event_access_feasible(
            state, period, action, contract, adapter, phase_tick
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
                "cb_end_tick": cb_end,
            }
        )

    for window_index, ((window_start, window_end), quota) in enumerate(
        zip(period_windows(contract, period), action.quotas)
    ):
        used: set[Tuple[str, int]] = set()
        for category, amount in enumerate(quota):
            candidates = [
                item
                for item in BASE._candidate_fragments(live, category, window_start)
                if (item[0].spec.message_id, item[1]) not in used
            ]
            for state, fragment_index, fragment in candidates[:amount]:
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
                        "window_start_tick": window_start,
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


def simulate_episode(
    specs: Sequence[MessageSpec],
    actions: Sequence[SuSlowAction],
    outcomes: ExplicitOutcomes,
    *,
    phase_tick: int = 0,
    contract: Dict[str, Any] | None = None,
) -> SimulationResult:
    contract = load_contract() if contract is None else contract
    adapter = build_adapter(contract)
    service = BASE.load_service_contract()
    for action in actions:
        validate_action(action, contract)
    messages = {spec.message_id: BASE._new_state(spec, adapter) for spec in specs}
    if len(messages) != len(specs):
        raise ValueError("message ids must be unique")
    repeat = contract["time_grid"]["su_repeat_ticks"]
    if any(spec.generation_tick % repeat for spec in specs):
        raise ValueError("arrivals must lie on the registered 1 ms boundary")
    arrivals: MutableMapping[int, List[MessageState]] = defaultdict(list)
    for state in messages.values():
        arrivals[state.spec.generation_tick // repeat].append(state)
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
            contract,
            adapter,
            service,
            access_log,
            data_log,
            phase_tick,
        )
    records, deliveries = BASE.schedule_cqf(messages, adapter, phase_tick)
    for message_id, delivery_tick in deliveries.items():
        messages[message_id].delivery_tick = delivery_tick
    return SimulationResult(messages, records, tuple(access_log), tuple(data_log))


def _empty_quotas() -> List[Tuple[int, int, int]]:
    return [(0, 0, 0) for _ in range(8)]


def preflight_summary(contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    minimal = _empty_quotas()
    minimal[0] = (3, 0, 0)
    for index in range(1, 8):
        minimal[index] = (4, 0, 0)
    capacity_action = SuSlowAction(1, 1, 1, tuple(minimal))
    validate_action(capacity_action, contract)

    event_quotas = _empty_quotas()
    for index in range(1, 8):
        event_quotas[index] = (0, 1, 0)
    timely_action = SuSlowAction(1, 1, 2208, tuple(event_quotas))
    late_action = SuSlowAction(1, 1, 2209, tuple(event_quotas))
    event = MessageSpec("e", "emergency_stop", "event", 0, 30720, 20, 2)
    event_outcomes = ExplicitOutcomes(
        access_units={("e", 0): 0},
        detections={("e", 0): True},
        data_success={("e", 0, 0): True},
    )
    timely = simulate_episode((event,), (timely_action,), event_outcomes, contract=contract)
    late = simulate_episode((event,), (late_action,), ExplicitOutcomes({}, {}, {}), contract=contract)

    periodic_quotas = _empty_quotas()
    periodic_quotas[0] = (1, 0, 0)
    periodic_action = SuSlowAction(1, 1, 1, tuple(periodic_quotas))
    periodic = MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1)
    periodic_result = simulate_episode(
        (periodic,),
        (periodic_action,),
        ExplicitOutcomes({}, {}, {("p", 0, 0): True}),
        contract=contract,
    )

    conservative_endpoint_thresholds = {
        (1, 1): 6592,
        (1, 2): 2208,
        (1, 3): None,
        (1, 4): None,
        (1, 5): None,
        (1, 6): None,
        (2, 1): 37312,
        (2, 2): 32928,
        (2, 3): 13168,
        (2, 4): 13168,
        (2, 5): 13168,
        (2, 6): 13168,
        (5, 1): 129472,
        (5, 2): 125088,
        (5, 3): 105328,
        (5, 4): 105328,
        (5, 5): 105328,
        (5, 6): 105328,
    }
    coexistence_endpoint_thresholds = {
        **conservative_endpoint_thresholds,
        (2, 3): 28528,
        (5, 3): 120688,
    }
    implemented_thresholds = {
        key: maximum_feasible_response_delay(
            key[0] * contract["time_grid"]["ticks_per_ms"], key[1], contract
        )
        for key in conservative_endpoint_thresholds
    }
    conservative_contract = deepcopy(contract)
    conservative_contract["resource_ledger"]["implemented_s_residual_branch"] = (
        "conservative_cb_exclusive"
    )
    conservative_thresholds = {
        key: maximum_feasible_response_delay(
            key[0] * contract["time_grid"]["ticks_per_ms"],
            key[1],
            conservative_contract,
        )
        for key in conservative_endpoint_thresholds
    }

    classes = response_equivalence_classes(contract)
    controls = {
        "eight_nonoverlapping_windows_cover_s_residual_and_full_u": (
            len(period_windows(contract, 0)) == 8
            and all(
                left[1] <= right[0]
                for left, right in zip(
                    period_windows(contract, 0), period_windows(contract, 0)[1:]
                )
            )
            and period_windows(contract, 0)[-1][1] == 30720
        ),
        "minimal_cb_geometry_provides_31_data_lanes": (
            sum(lane_caps(capacity_action, contract)) == 31
            and scalar_cost(capacity_action, contract) == 746
        ),
        "positive_response_skips_same_boundary_u_pair": (
            timely.data_log[0]["window"] == 2
            and timely.data_log[0]["window_start_tick"] == 17568
        ),
        "one_ms_two_hop_threshold_matches_endpoint_diagnostic": (
            timely.messages["e"].delivery_tick == 30720
            and late.messages["e"].delivery_tick is None
            and not late.access_log
        ),
        "cb_exclusive_branch_matches_all_18_prior_endpoint_thresholds": (
            conservative_thresholds == conservative_endpoint_thresholds
        ),
        "frequency_coexistence_refines_only_registered_threshold_cells": (
            implemented_thresholds == coexistence_endpoint_thresholds
        ),
        "periodic_can_use_frequency_disjoint_s_residual": (
            periodic_result.data_log[0]["window"] == 0
            and periodic_result.messages["p"].delivery_tick == 23040
        ),
        "response_coordinate_is_finite_and_nonzero": (
            len(classes) > 1
            and classes[0]["minimum_delay_ticks"] == 1
            and classes[0]["maximum_delay_ticks"] == 2208
        ),
        "no_business_execution": all(
            value == 0 for value in contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_SU_SERVICE_ADAPTER_TECHNICAL_PREFLIGHT__ERROR_PHASE_DIAGRAM_NOT_EXECUTED",
        "controls": controls,
        "window_lane_caps_for_minimal_cb": list(lane_caps(capacity_action, contract)),
        "maximum_data_tbs_per_ms_for_minimal_cb": sum(lane_caps(capacity_action, contract)),
        "conservative_cb_exclusive_maximum_data_tbs_per_ms": sum(
            lane_caps(capacity_action, conservative_contract)
        ),
        "minimal_cb_full_capacity_scalar_cost": scalar_cost(capacity_action, contract),
        "response_equivalence_class_count": len(classes),
        "first_response_equivalence_classes": list(classes[:4]),
        "boundary_witness": {
            "response_delay_2208_delivery_tick": timely.messages["e"].delivery_tick,
            "response_delay_2209_delivery_tick": late.messages["e"].delivery_tick,
        },
        "implemented_endpoint_thresholds": {
            f"deadline_{deadline_ms}ms_hops_{hops}": value
            for (deadline_ms, hops), value in implemented_thresholds.items()
        },
        "conservative_endpoint_thresholds": {
            f"deadline_{deadline_ms}ms_hops_{hops}": value
            for (deadline_ms, hops), value in conservative_thresholds.items()
        },
        "interpretation": {
            "established": "The SU calendar, both registered S-slot sharing branches, per-window geometry, complete-message timing, and causal report eligibility are internally consistent under explicit outcomes.",
            "not_established": "No p_det/p_data calibration, stochastic business result, strong-baseline gap, VQ benefit, or RL value has been evaluated.",
            "next_step": "Execute the no-training p_det-by-p_data conditional phase diagram on admissible deadline/hop cells before any E1-B controller comparison.",
        },
        **contract["execution_bounds"],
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
