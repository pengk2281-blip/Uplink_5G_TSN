"""Causal one-period-lead runtime for aggregate SU resource actions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research.jf_r20_vq_stagea_causal_runtime_v1_5_1 import OnlineCqfPipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "configs" / "jf_r20_vq_su_aggregate_causal_runtime_v1.json"


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def action_record(action: A.SuAggregateAction) -> Dict[str, Any]:
    return {
        "n_rb": action.n_rb,
        "g": action.g,
        "budgets": action.budgets,
    }


class SuAggregateServiceSession:
    def __init__(
        self,
        specs: Sequence[K.MessageSpec],
        outcomes: K.ExplicitOutcomes,
        initial_action: A.SuAggregateAction,
        *,
        response_delay_ticks: int,
        reclaim_mode: str = "no_cross_category_reclaim",
        phase_tick: int = 0,
        service_contract: Dict[str, Any] | None = None,
    ) -> None:
        self.service_contract = K.load_contract() if service_contract is None else service_contract
        A.validate_action(initial_action, response_delay_ticks, self.service_contract)
        self.adapter = K.build_adapter(self.service_contract)
        self.service = K.BASE.load_service_contract()
        self.outcomes = outcomes
        self.response_delay_ticks = response_delay_ticks
        if reclaim_mode not in {
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        }:
            raise ValueError("unknown aggregate-budget reclaim mode")
        self.reclaim_mode = reclaim_mode
        self.messages = {
            spec.message_id: K.BASE._new_state(spec, self.adapter) for spec in specs
        }
        if len(self.messages) != len(specs):
            raise ValueError("message ids must be unique")
        repeat = self.service_contract["time_grid"]["su_repeat_ticks"]
        if any(spec.generation_tick % repeat for spec in specs):
            raise ValueError("arrivals must lie on the registered 1 ms boundary")
        self.arrivals: MutableMapping[int, List[K.MessageState]] = defaultdict(list)
        for state in self.messages.values():
            self.arrivals[state.spec.generation_tick // repeat].append(state)
        self.live: Dict[str, K.MessageState] = {}
        self.access_log: List[Dict[str, Any]] = []
        self.data_log: List[Dict[str, Any]] = []
        self.applied_actions: List[A.SuAggregateAction] = []
        self.decided_actions: List[A.SuAggregateAction] = []
        self.active_action = initial_action
        self.cqf = OnlineCqfPipeline(self.messages, self.adapter, phase_tick)
        self.phase_tick = phase_tick
        self.period = 0
        self._begun = False

    @property
    def ticks_per_ms(self) -> int:
        return self.service_contract["time_grid"]["ticks_per_ms"]

    def _observation(self, tick: int) -> Dict[str, Any]:
        pending_periodic = 0
        pending_reported_event = 0
        recovery_fragments = 0
        pending_periodic_by_class: MutableMapping[str, int] = defaultdict(int)
        pending_reported_event_by_class: MutableMapping[str, int] = defaultdict(int)
        recovery_by_class: MutableMapping[str, int] = defaultdict(int)
        delivered: MutableMapping[str, int] = defaultdict(int)
        timely_delivered: MutableMapping[str, int] = defaultdict(int)
        for state in self.live.values():
            if state.delivery_tick is not None and state.delivery_tick <= tick:
                delivered[state.spec.class_id] += 1
                if state.delivery_tick <= state.spec.deadline_tick:
                    timely_delivered[state.spec.class_id] += 1
            if K.BASE._radio_parent_inactive(state, tick):
                continue
            outstanding = [
                fragment
                for fragment in state.fragments
                if not fragment.acked and not fragment.failed
            ]
            recovery_count = sum(fragment.attempts == 1 for fragment in outstanding)
            recovery_fragments += recovery_count
            recovery_by_class[state.spec.class_id] += recovery_count
            if state.spec.kind == "periodic":
                pending_periodic += len(outstanding)
                pending_periodic_by_class[state.spec.class_id] += len(outstanding)
            elif state.reported:
                pending_reported_event += len(outstanding)
                pending_reported_event_by_class[state.spec.class_id] += len(outstanding)

        previous_period = self.period - 1
        previous_access = [
            row for row in self.access_log if row["period"] == previous_period
        ]
        previous_data = [
            row for row in self.data_log if row["period"] == previous_period
        ]
        occupied_units = {row["unit"] for row in previous_access}
        singleton_units = {
            row["unit"] for row in previous_access if row["singleton"]
        }
        previous_action = (
            self.applied_actions[previous_period]
            if 0 <= previous_period < len(self.applied_actions)
            else None
        )
        return {
            "period": self.period,
            "tick": tick,
            "periodic_phase": self.period % 4,
            "pending_periodic_fragments": pending_periodic,
            "pending_periodic_fragments_by_class": dict(
                sorted(pending_periodic_by_class.items())
            ),
            "pending_reported_event_fragments": pending_reported_event,
            "pending_reported_event_fragments_by_class": dict(
                sorted(pending_reported_event_by_class.items())
            ),
            "recovery_fragments": recovery_fragments,
            "recovery_fragments_by_class": dict(sorted(recovery_by_class.items())),
            "pending_gateway_or_cqf_messages": self.cqf.pending_public_count(tick),
            "delivered_by_class": dict(sorted(delivered.items())),
            "timely_delivered_by_class": dict(sorted(timely_delivered.items())),
            "completed_cb_feedback_previous_period": {
                "available": previous_action is not None,
                "idle_units": (
                    previous_action.g - len(occupied_units)
                    if previous_action is not None
                    else 0
                ),
                "singleton_units": len(singleton_units),
                "collision_units": len(occupied_units - singleton_units),
                "detected_reports": sum(row["detected"] for row in previous_access),
            },
            "public_data_feedback_previous_period": {
                "available": previous_action is not None,
                "ack": sum(row["success"] for row in previous_data),
                "nack": sum(not row["success"] for row in previous_data),
            },
            "previous_applied_action": (
                None if previous_action is None else action_record(previous_action)
            ),
            "current_committed_action": action_record(self.active_action),
            "selected_action_effective_period": self.period + 1,
            "fixed_response_delay_ticks": self.response_delay_ticks,
            "fixed_reclaim_mode": self.reclaim_mode,
            "unreported_event_count_exposed": False,
            "future_outcomes_exposed": False,
        }

    def begin_period(self) -> Dict[str, Any]:
        if self._begun:
            raise RuntimeError("current period already begun")
        tick = self.period * self.ticks_per_ms
        self.cqf.advance(tick)
        for state in self.arrivals.get(self.period, ()):
            self.live[state.spec.message_id] = state
        self._begun = True
        return self._observation(tick)

    def commit_next_action(self, next_action: A.SuAggregateAction) -> Dict[str, Any]:
        if not self._begun:
            raise RuntimeError("begin_period must precede commit_next_action")
        A.validate_action(
            next_action, self.response_delay_ticks, self.service_contract
        )
        applied = self.active_action
        new_gateway = A._run_radio_period(
            self.live,
            (),
            self.period,
            applied,
            self.outcomes,
            self.response_delay_ticks,
            self.service_contract,
            self.adapter,
            self.service,
            self.access_log,
            self.data_log,
            self.phase_tick,
            self.reclaim_mode,
        )
        for message_id in new_gateway:
            self.cqf.enqueue_external(message_id)
        self.applied_actions.append(applied)
        self.decided_actions.append(next_action)
        self.active_action = next_action
        self.period += 1
        end_tick = self.period * self.ticks_per_ms
        self.cqf.advance(end_tick)
        self._begun = False
        return self._observation(end_tick)

    def finish(self) -> K.SimulationResult:
        if self._begun:
            raise RuntimeError("commit the next action before finish")
        last_deadline = max(
            (state.spec.deadline_tick for state in self.messages.values()), default=0
        )
        self.cqf.advance(last_deadline)
        return K.SimulationResult(
            self.messages,
            tuple(self.cqf.records),
            tuple(self.access_log),
            tuple(self.data_log),
        )


def run_causal_episode(
    specs: Sequence[K.MessageSpec],
    period_count: int,
    outcomes: K.ExplicitOutcomes,
    initial_action: A.SuAggregateAction,
    policy: Callable[[Mapping[str, Any]], A.SuAggregateAction],
    *,
    response_delay_ticks: int,
    reclaim_mode: str = "no_cross_category_reclaim",
    phase_tick: int = 0,
    service_contract: Dict[str, Any] | None = None,
) -> Tuple[
    K.SimulationResult,
    Tuple[Dict[str, Any], ...],
    Tuple[A.SuAggregateAction, ...],
    Tuple[A.SuAggregateAction, ...],
]:
    if period_count < 1:
        raise ValueError("period_count must be positive")
    session = SuAggregateServiceSession(
        specs,
        outcomes,
        initial_action,
        response_delay_ticks=response_delay_ticks,
        reclaim_mode=reclaim_mode,
        phase_tick=phase_tick,
        service_contract=service_contract,
    )
    observations: List[Dict[str, Any]] = []
    for _ in range(period_count):
        observation = session.begin_period()
        observations.append(observation)
        session.commit_next_action(policy(observation))
    return (
        session.finish(),
        tuple(observations),
        tuple(session.applied_actions),
        tuple(session.decided_actions),
    )


def preflight_summary(
    runtime_contract: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    runtime_contract = load_contract() if runtime_contract is None else runtime_contract
    assert runtime_contract["timing"]["configuration_lead_periods"] == 1

    initial = A.SuAggregateAction(1, 1, (1, 0, 30))
    precommitted = A.SuAggregateAction(1, 2, (0, 31, 0))
    feedback_selected = A.SuAggregateAction(1, 3, (1, 30, 0))
    specs = (
        K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1),
        K.MessageSpec("e", "level_alarm", "event", 0, 153600, 20, 1),
    )
    outcomes = K.ExplicitOutcomes(
        access_units={("e", 0): 0},
        detections={("e", 0): True},
        data_success={("p", 0, 0): True, ("e", 0, 0): True},
    )

    def policy(observation: Mapping[str, Any]) -> A.SuAggregateAction:
        if observation["period"] == 0:
            return precommitted
        if observation["completed_cb_feedback_previous_period"]["detected_reports"]:
            return feedback_selected
        return initial

    response_delay_ticks = 2208
    result, observations, applied, decided = run_causal_episode(
        specs,
        3,
        outcomes,
        initial,
        policy,
        response_delay_ticks=response_delay_ticks,
    )
    fixed = A.simulate_episode(
        specs,
        applied,
        outcomes,
        response_delay_ticks=response_delay_ticks,
    )
    controls = {
        "one_period_configuration_lead_is_observed": (
            applied == (initial, precommitted, feedback_selected)
            and decided == (precommitted, feedback_selected, initial)
        ),
        "current_unreported_event_is_hidden": (
            observations[0]["pending_reported_event_fragments"] == 0
            and observations[0]["unreported_event_count_exposed"] is False
        ),
        "completed_feedback_only_affects_period_plus_one": (
            observations[1]["completed_cb_feedback_previous_period"]["detected_reports"] == 1
            and observations[1]["current_committed_action"]["g"] == 2
            and applied[2].g == 3
        ),
        "response_delay_is_fixed_outside_actions": (
            all(
                "response_delay_ticks" not in action_record(action)
                for action in applied + decided
            )
            and all(
                observation["fixed_response_delay_ticks"] == response_delay_ticks
                for observation in observations
            )
        ),
        "incremental_runtime_matches_fixed_applied_calendar": (
            {key: value.delivery_tick for key, value in result.messages.items()}
            == {key: value.delivery_tick for key, value in fixed.messages.items()}
        ),
        "mixed_complete_endpoints_hold": (
            result.timely_by_class() == {"A0": (1, 1), "level_alarm": (1, 1)}
        ),
        "no_future_tape_is_exposed": all(
            observation["future_outcomes_exposed"] is False
            for observation in observations
        ),
        "no_business_execution": all(
            value == 0 for value in runtime_contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_SU_AGGREGATE_CAUSAL_ONE_PERIOD_LEAD_RUNTIME__ALLOW_FAIR_OPTIMIZER_PROTOCOL",
        "controls": controls,
        "applied_g_calendar": [action.g for action in applied],
        "decided_g_calendar": [action.g for action in decided],
        "applied_budget_calendar": [action.budgets for action in applied],
        "decided_budget_calendar": [action.budgets for action in decided],
        "first_observation": observations[0],
        "second_observation": observations[1],
        "interpretation": {
            "established": "Aggregate SU actions obey one-period configuration lead, use only completed public feedback, and match the identical fixed applied-action calendar.",
            "not_established": "No business endpoint comparison, optimized static, load rule, VQ-DPP, planner, or RL has been evaluated.",
            "next_step": "Freeze the exact-menu static and fair challenger protocol, including a common causal reclaim sensitivity branch, before any business execution.",
        },
        **runtime_contract["execution_bounds"],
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
