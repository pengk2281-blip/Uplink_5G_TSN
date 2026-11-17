"""Target-blind bound logic for JF-R20-VQ Stage A v1.2.

This module records two facts needed before business-value execution:

1. actionwise performance improvement does not order the value-of-information
   gap between an oracle and an optimized static action;
2. occupancy must remain a distribution through nonlinear capacity truncation.

No project scenario value, controller, optimizer, or training is evaluated.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple


def optimized_static_value(values: Sequence[Sequence[float]], probabilities: Sequence[float]) -> float:
    if not values or len(values) != len(probabilities):
        raise ValueError("state values and probabilities must align")
    action_count = len(values[0])
    if action_count == 0 or any(len(row) != action_count for row in values):
        raise ValueError("all states must share one nonempty action set")
    if abs(sum(probabilities) - 1.0) > 1e-12:
        raise ValueError("probability mass must be one")
    return max(
        sum(probabilities[state] * values[state][action] for state in range(len(values)))
        for action in range(action_count)
    )


def state_oracle_value(values: Sequence[Sequence[float]], probabilities: Sequence[float]) -> float:
    if not values or len(values) != len(probabilities):
        raise ValueError("state values and probabilities must align")
    return sum(probability * max(row) for probability, row in zip(probabilities, values))


def adaptation_gap(values: Sequence[Sequence[float]], probabilities: Sequence[float]) -> float:
    return state_oracle_value(values, probabilities) - optimized_static_value(values, probabilities)


def valid_cross_envelope_gap_upper(
    actionwise_lower: Sequence[Sequence[float]],
    actionwise_upper: Sequence[Sequence[float]],
    probabilities: Sequence[float],
) -> float:
    """Valid upper bound on a true oracle-minus-static gap.

    If ``lower <= true <= upper`` for every state-action cell, then the true
    oracle is at most ``E[max upper]`` and the true optimized static value is
    at least ``max_a E[lower_a]``.  A within-upper-model adaptation gap has no
    such ordering guarantee.
    """

    if len(actionwise_lower) != len(actionwise_upper):
        raise ValueError("lower and upper state sets must align")
    for lower_row, upper_row in zip(actionwise_lower, actionwise_upper):
        if len(lower_row) != len(upper_row):
            raise ValueError("lower and upper action sets must align")
        if any(lower > upper for lower, upper in zip(lower_row, upper_row)):
            raise ValueError("actionwise lower exceeds upper")
    return state_oracle_value(actionwise_upper, probabilities) - optimized_static_value(
        actionwise_lower, probabilities
    )


def singleton_distribution(active_devices: int, g: int) -> Tuple[float, ...]:
    """Exact distribution of singleton TF units for uniform occupancy.

    State is (empty bins, singleton bins); bins with at least two users are the
    remaining bins.  The returned index is the singleton count.
    """

    if active_devices < 0 or g < 1:
        raise ValueError("active_devices >= 0 and g >= 1 required")
    states: Dict[Tuple[int, int], float] = {(g, 0): 1.0}
    for _ in range(active_devices):
        next_states: Dict[Tuple[int, int], float] = defaultdict(float)
        for (empty, singleton), probability in states.items():
            collided = g - empty - singleton
            if empty:
                next_states[(empty - 1, singleton + 1)] += probability * empty / g
            if singleton:
                next_states[(empty, singleton - 1)] += probability * singleton / g
            if collided:
                next_states[(empty, singleton)] += probability * collided / g
        states = next_states
    result = [0.0] * (min(active_devices, g) + 1)
    for (_, singleton), probability in states.items():
        result[singleton] += probability
    assert abs(sum(result) - 1.0) < 1e-12
    return tuple(result)


def expected_truncated_singletons(active_devices: int, g: int, capacity: int) -> float:
    if capacity < 0:
        raise ValueError("capacity must be nonnegative")
    distribution = singleton_distribution(active_devices, g)
    return sum(min(singletons, capacity) * probability for singletons, probability in enumerate(distribution))


def audit_summary() -> Dict[str, object]:
    probabilities = (0.5, 0.5)
    shared_signature = ((1.0, 0.6), (0.0, 1.0))
    collision_free = ((1.0, 0.6), (1.0, 1.0))
    shared_gap = adaptation_gap(shared_signature, probabilities)
    optimistic_gap = adaptation_gap(collision_free, probabilities)
    cross_upper = valid_cross_envelope_gap_upper(
        shared_signature, collision_free, probabilities
    )

    distribution = singleton_distribution(2, 2)
    true_truncated = expected_truncated_singletons(2, 2, 1)
    mean_singletons = sum(index * probability for index, probability in enumerate(distribution))
    plug_in = min(mean_singletons, 1)
    return {
        "status": "PASS_BOUND_LOGIC_CORRECTION__FULL_STAGE_A_NOT_EXECUTED",
        "gap_counterexample": {
            "shared_signature_gap": shared_gap,
            "collision_free_with_actionwise_higher_values_gap": optimistic_gap,
            "valid_cross_envelope_gap_upper": cross_upper,
            "actionwise_upper_does_not_upper_bound_within_model_gap": optimistic_gap < shared_gap,
        },
        "occupancy_counterexample": {
            "n": 2,
            "g": 2,
            "singleton_distribution": distribution,
            "capacity": 1,
            "expected_min_singletons_capacity": true_truncated,
            "min_expected_singletons_capacity": plug_in,
            "plug_in_is_invalid": plug_in != true_truncated,
        },
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    del argv
    print(json.dumps(audit_summary(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
