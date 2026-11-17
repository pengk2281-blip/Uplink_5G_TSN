"""Causal stepping runtime for the v1.5.1 Stage A message service kernel.

The runtime exposes only public aggregate state at each 1 ms decision instant.
It reuses the already validated radio-period transition and implements CQF as
an incremental pipeline.  No policy or optimizer is defined here.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Sequence, Tuple

from r20_6g_tsn.research.jf_r20_vq_stagea_message_kernel_v1_5_1 import (
    CqfServiceRecord,
    ExplicitOutcomes,
    MessageSpec,
    MessageState,
    SimulationResult,
    SlowAction,
    _new_state,
    _radio_parent_inactive,
    _run_radio_period,
    load_adapter_contract,
    load_service_contract,
    simulate_episode,
    strict_next_boundary,
)


class OnlineCqfPipeline:
    def __init__(
        self,
        messages: MutableMapping[str, MessageState],
        adapter: Dict[str, Any],
        phase_tick: int,
    ) -> None:
        self.messages = messages
        self.adapter = adapter
        self.phase_tick = phase_tick
        self.cycle = adapter["tsn_adapter"]["cycle_ticks"]
        if not 0 <= phase_tick < self.cycle:
            raise ValueError("phase must lie inside one CQF cycle")
        self.frame_cap = adapter["tsn_adapter"]["per_switch_frame_count_cap"]
        self.bit_cap = adapter["tsn_adapter"]["cycle_bit_budget"]
        self.max_hops = max(adapter["tsn_adapter"]["hop_count_classes"])
        self.queues: List[Dict[str, int]] = [dict() for _ in range(self.max_hops)]
        self.records: List[CqfServiceRecord] = []
        self.next_boundary = phase_tick

    def enqueue_external(self, message_id: str) -> None:
        state = self.messages[message_id]
        if state.gateway_entry_tick is None:
            raise ValueError("message has not reached the gateway")
        self.queues[0][message_id] = strict_next_boundary(
            state.gateway_entry_tick, self.phase_tick, self.cycle
        )

    def _serve_link(self, hop_index: int, boundary: int) -> None:
        queue = self.queues[hop_index]
        candidates = sorted(
            (message_id for message_id, ready in queue.items() if ready <= boundary),
            key=lambda message_id: (
                self.messages[message_id].spec.deadline_tick,
                self.messages[message_id].spec.generation_tick,
                message_id,
            ),
        )
        hopeless = [
            message_id
            for message_id in candidates
            if boundary
            + (self.messages[message_id].spec.hop_count - hop_index) * self.cycle
            > self.messages[message_id].spec.deadline_tick
        ]
        for message_id in hopeless:
            del queue[message_id]
        candidates = [message_id for message_id in candidates if message_id not in hopeless]

        selected: List[str] = []
        used_bits = 0
        for message_id in candidates:
            wire_bits = 8 * (self.messages[message_id].spec.payload_bytes + 64)
            if wire_bits > self.bit_cap:
                del queue[message_id]
                continue
            if len(selected) >= self.frame_cap or used_bits + wire_bits > self.bit_cap:
                break
            selected.append(message_id)
            used_bits += wire_bits
        for message_id in selected:
            del queue[message_id]
            completion = boundary + self.cycle
            self.records.append(
                CqfServiceRecord(message_id, hop_index, boundary, completion)
            )
            state = self.messages[message_id]
            if hop_index + 1 == state.spec.hop_count:
                state.delivery_tick = completion
            else:
                # Internal CQF handoff is inclusive at the next cycle boundary:
                # the frame was received over [boundary, completion).
                self.queues[hop_index + 1][message_id] = completion

    def advance(self, through_tick: int) -> None:
        if through_tick < 0:
            raise ValueError("cannot advance to negative time")
        while self.next_boundary <= through_tick:
            for hop_index in range(self.max_hops):
                self._serve_link(hop_index, self.next_boundary)
            self.next_boundary += self.cycle

    def pending_public_count(self, tick: int) -> int:
        return sum(
            state.gateway_entry_tick is not None
            and state.gateway_entry_tick <= tick
            and (state.delivery_tick is None or state.delivery_tick > tick)
            for state in self.messages.values()
        )


class MessageServiceSession:
    def __init__(
        self,
        specs: Sequence[MessageSpec],
        outcomes: ExplicitOutcomes,
        *,
        phase_tick: int = 0,
        adapter: Dict[str, Any] | None = None,
        service: Dict[str, Any] | None = None,
    ) -> None:
        self.adapter = load_adapter_contract() if adapter is None else adapter
        self.service = load_service_contract() if service is None else service
        self.outcomes = outcomes
        self.messages = {spec.message_id: _new_state(spec, self.adapter) for spec in specs}
        if len(self.messages) != len(specs):
            raise ValueError("message ids must be unique")
        ticks_per_ms = self.adapter["time_adapter"]["ticks_per_ms"]
        if any(spec.generation_tick % ticks_per_ms for spec in specs):
            raise ValueError("Stage A arrivals must lie on registered boundaries")
        self.arrivals: MutableMapping[int, List[MessageState]] = defaultdict(list)
        for state in self.messages.values():
            self.arrivals[state.spec.generation_tick // ticks_per_ms].append(state)
        self.live: Dict[str, MessageState] = {}
        self.access_log: List[Dict[str, Any]] = []
        self.data_log: List[Dict[str, Any]] = []
        self.actions: List[SlowAction] = []
        self.cqf = OnlineCqfPipeline(self.messages, self.adapter, phase_tick)
        self.phase_tick = phase_tick
        self.period = 0
        self._begun = False

    @property
    def ticks_per_ms(self) -> int:
        return self.adapter["time_adapter"]["ticks_per_ms"]

    def _observation(self, tick: int) -> Dict[str, Any]:
        pending_periodic = 0
        pending_reported_event = 0
        recovery_fragments = 0
        delivered: MutableMapping[str, int] = defaultdict(int)
        for state in self.live.values():
            if state.delivery_tick is not None and state.delivery_tick <= tick:
                delivered[state.spec.class_id] += 1
            if _radio_parent_inactive(state, tick):
                continue
            outstanding = [
                fragment
                for fragment in state.fragments
                if not fragment.acked and not fragment.failed
            ]
            recovery_fragments += sum(fragment.attempts == 1 for fragment in outstanding)
            if state.spec.kind == "periodic":
                pending_periodic += len(outstanding)
            elif state.reported:
                pending_reported_event += len(outstanding)

        previous_period = self.period - 1
        previous_access = [
            row for row in self.access_log if row["period"] == previous_period
        ]
        previous_data = [row for row in self.data_log if row["period"] == previous_period]
        occupied_units = {row["unit"] for row in previous_access}
        singleton_units = {
            row["unit"] for row in previous_access if row["singleton"]
        }
        collision_units = occupied_units - singleton_units
        previous_action = (
            self.actions[previous_period]
            if 0 <= previous_period < len(self.actions)
            else None
        )
        idle_units = (
            previous_action.g - len(occupied_units) if previous_action is not None else 0
        )
        return {
            "period": self.period,
            "tick": tick,
            "periodic_phase": self.period % 4,
            "pending_periodic_fragments": pending_periodic,
            "pending_reported_event_fragments": pending_reported_event,
            "recovery_fragments": recovery_fragments,
            "pending_gateway_or_cqf_messages": self.cqf.pending_public_count(tick),
            "delivered_by_class": dict(sorted(delivered.items())),
            "completed_cb_feedback_previous_period": {
                "available": previous_action is not None,
                "idle_units": idle_units,
                "singleton_units": len(singleton_units),
                "collision_units": len(collision_units),
                "detected_reports": sum(row["detected"] for row in previous_access),
            },
            "public_data_feedback_previous_period": {
                "available": previous_action is not None,
                "ack": sum(row["success"] for row in previous_data),
                "nack": sum(not row["success"] for row in previous_data),
            },
            "previous_applied_action": (
                None
                if previous_action is None
                else {
                    "n_rb": previous_action.n_rb,
                    "n_symbols": previous_action.n_symbols,
                    "g": previous_action.g,
                    "slot": previous_action.slot,
                    "start_symbol": previous_action.start_symbol,
                    "response_delay_ticks": previous_action.response_delay_ticks,
                    "quotas": previous_action.quotas,
                }
            ),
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

    def apply_action(self, action: SlowAction) -> Dict[str, Any]:
        if not self._begun:
            raise RuntimeError("begin_period must precede apply_action")
        new_gateway = _run_radio_period(
            self.live,
            (),
            self.period,
            action,
            self.outcomes,
            self.adapter,
            self.service,
            self.access_log,
            self.data_log,
            self.phase_tick,
        )
        for message_id in new_gateway:
            self.cqf.enqueue_external(message_id)
        self.actions.append(action)
        self.period += 1
        end_tick = self.period * self.ticks_per_ms
        self.cqf.advance(end_tick)
        self._begun = False
        return self._observation(end_tick)

    def finish(self) -> SimulationResult:
        if self._begun:
            raise RuntimeError("apply the current period action before finish")
        last_deadline = max(
            (state.spec.deadline_tick for state in self.messages.values()), default=0
        )
        self.cqf.advance(last_deadline)
        return SimulationResult(
            self.messages,
            tuple(self.cqf.records),
            tuple(self.access_log),
            tuple(self.data_log),
        )


def run_causal_episode(
    specs: Sequence[MessageSpec],
    period_count: int,
    outcomes: ExplicitOutcomes,
    policy: Callable[[Mapping[str, Any]], SlowAction],
    *,
    phase_tick: int = 0,
) -> Tuple[SimulationResult, Tuple[Dict[str, Any], ...], Tuple[SlowAction, ...]]:
    if period_count < 1:
        raise ValueError("period_count must be positive")
    session = MessageServiceSession(specs, outcomes, phase_tick=phase_tick)
    observations: List[Dict[str, Any]] = []
    actions: List[SlowAction] = []
    for _ in range(period_count):
        observation = session.begin_period()
        action = policy(observation)
        observations.append(observation)
        actions.append(action)
        session.apply_action(action)
    return session.finish(), tuple(observations), tuple(actions)


def causal_runtime_preflight() -> Dict[str, Any]:
    action = SlowAction(1, 1, 1, 0, 0, 1000, ((1, 1, 0), (0, 0, 1)))
    specs = (
        MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1),
        MessageSpec("e", "level", "event", 0, 153600, 31, 2),
    )
    outcomes = ExplicitOutcomes(
        access_units={("e", 0): 0},
        detections={("e", 0): True},
        data_success={
            ("p", 0, 0): False,
            ("p", 0, 1): True,
            ("e", 0, 0): True,
        },
    )
    phase_tick = 3000
    result, observations, actions = run_causal_episode(
        specs, 1, outcomes, lambda observation: action, phase_tick=phase_tick
    )
    fixed = simulate_episode(specs, (action,), outcomes, phase_tick=phase_tick)
    hidden = observations[0]["unreported_event_count_exposed"] is False
    no_future = observations[0]["future_outcomes_exposed"] is False
    action_roundtrip = actions == (action,)
    endpoint = result.timely_by_class() == {"A0": (1, 1), "level": (1, 1)}
    controls = {
        "unreported_current_event_count_hidden": hidden,
        "future_random_outcomes_hidden": no_future,
        "policy_action_roundtrip": action_roundtrip,
        "mixed_periodic_event_complete_endpoint": endpoint,
        "nonzero_phase_matches_fixed_episode": (
            {
                key: state.delivery_tick for key, state in result.messages.items()
            }
            == {
                key: state.delivery_tick for key, state in fixed.messages.items()
            }
        ),
    }
    assert all(controls.values())
    return {
        "status": "PASS_CAUSAL_RUNTIME_INTERFACE__ALLOW_TARGET_BLIND_ACTION_MENU_CLOSURE",
        "controls": controls,
        "first_observation": observations[0],
        "actions_evaluated_as_policies": 0,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "optimizer_constructions": 0,
        "training_updates": 0,
        "confirmation_accesses": 0,
    }


def main() -> int:
    import json

    print(json.dumps(causal_runtime_preflight(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
