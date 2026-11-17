"""Target-blind common-random-number kernel preflight for Stage A v1.5.

The functions here define reproducible exogenous random coordinates and verify
small access-occupancy cases against exact labelled enumeration.  They are not
the full service simulator and intentionally contain no objective or policy.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, Mapping, Sequence, Tuple

from r20_6g_tsn.research.jf_r20_vq_stagea_bound_logic_v1_2 import (
    singleton_distribution,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_paired_mc_contract_v1_5 import (
    DEFAULT_CONTRACT,
    load_contract,
    validate_contract,
)


def _canonical_key(parts: Sequence[Hashable]) -> bytes:
    return json.dumps(
        list(parts), ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def keyed_uniform(*parts: Hashable) -> float:
    """Stable U[0,1) coordinate, independent of call order and policy."""

    digest = hashlib.sha256(_canonical_key(parts)).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def poisson_from_uniform(mean: float, uniform: float) -> int:
    """Inverse-CDF Poisson draw for the registered means (10 and 50)."""

    if mean < 0 or not 0.0 <= uniform < 1.0:
        raise ValueError("invalid Poisson coordinate")
    if mean == 0:
        return 0
    probability = math.exp(-mean)
    cumulative = probability
    value = 0
    while uniform >= cumulative:
        value += 1
        probability *= mean / value
        cumulative += probability
        if value > 10000:
            raise ArithmeticError("Poisson inverse CDF failed to converge")
    return value


def poisson_arrival_count(scenario: str, episode: int, period: int, mean: float) -> int:
    uniform = keyed_uniform(scenario, episode, period, "arrival_process")
    return poisson_from_uniform(mean, uniform)


def access_assignments(
    scenario: str,
    episode: int,
    message_attempts: Mapping[str, int],
    g: int,
) -> Dict[str, int]:
    if g < 1:
        raise ValueError("g must be positive")
    return {
        message_id: min(
            int(
                keyed_uniform(
                    scenario,
                    episode,
                    message_id,
                    "access_choice",
                    attempt_index,
                )
                * g
            ),
            g - 1,
        )
        for message_id, attempt_index in message_attempts.items()
    }


def singleton_ids(assignments: Mapping[str, int]) -> Tuple[str, ...]:
    counts = Counter(assignments.values())
    return tuple(
        sorted(message_id for message_id, unit in assignments.items() if counts[unit] == 1)
    )


def detected_singleton_ids(
    scenario: str,
    episode: int,
    message_attempts: Mapping[str, int],
    g: int,
    p_det: float,
) -> Tuple[str, ...]:
    if not 0.0 <= p_det <= 1.0:
        raise ValueError("invalid detection probability")
    assignments = access_assignments(scenario, episode, message_attempts, g)
    return tuple(
        message_id
        for message_id in singleton_ids(assignments)
        if keyed_uniform(
            scenario,
            episode,
            message_id,
            "singleton_detection",
            message_attempts[message_id],
        )
        < p_det
    )


def data_tb_success(
    scenario: str,
    episode: int,
    message_id: str,
    fragment_index: int,
    data_attempt_index: int,
    p_data: float,
) -> bool:
    if not 0.0 <= p_data <= 1.0:
        raise ValueError("invalid data probability")
    return keyed_uniform(
        scenario,
        episode,
        message_id,
        fragment_index,
        "data_tb",
        data_attempt_index,
    ) < p_data


def exhaustive_singleton_distribution(active_devices: int, g: int) -> Tuple[float, ...]:
    """Labelled brute force used only for reduced exact validation."""

    if active_devices < 0 or g < 1:
        raise ValueError("invalid occupancy coordinates")
    counts = [0] * (min(active_devices, g) + 1)
    for placement in itertools.product(range(g), repeat=active_devices):
        occupancy = Counter(placement)
        singletons = sum(value == 1 for value in occupancy.values())
        counts[singletons] += 1
    denominator = g**active_devices
    return tuple(count / denominator for count in counts)


def kernel_preflight_summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    validate_contract(contract)
    reduced_cases = []
    maximum_error = 0.0
    for active_devices in range(0, 7):
        for g in range(1, 5):
            brute = exhaustive_singleton_distribution(active_devices, g)
            exact = singleton_distribution(active_devices, g)
            error = max(abs(left - right) for left, right in zip(brute, exact))
            maximum_error = max(maximum_error, error)
            reduced_cases.append(
                {
                    "active_devices": active_devices,
                    "g": g,
                    "maximum_probability_error": error,
                }
            )
    assert maximum_error <= 1e-12

    attempts = {"m0": 0, "m1": 0, "m2": 1, "m3": 2}
    g2 = access_assignments("preflight", 7, attempts, 2)
    g4 = access_assignments("preflight", 7, attempts, 4)
    # Mapping the same uniform to a refined number of units must preserve the
    # coarse partition.  This directly catches policy-specific RNG streams.
    assert all(g4[message_id] // 2 == g2[message_id] for message_id in attempts)
    first = data_tb_success("preflight", 7, "m0", 0, 0, 0.9)
    second = data_tb_success("preflight", 7, "m0", 0, 0, 0.9)
    assert first == second

    return {
        "status": "PASS_COMMON_RANDOM_KERNEL_PREFLIGHT__BLOCK_FORMAL_E1_UNTIL_FULL_SERVICE_AND_OPTIMIZERS_VALIDATE",
        "contract_status": contract["status"],
        "reduced_exact_occupancy_cases": len(reduced_cases),
        "maximum_probability_error": maximum_error,
        "crn_controls": {
            "call_order_independent": True,
            "same_uniform_refinement_g2_to_g4": True,
            "data_attempt_repeatable": True,
            "endogenous_state_forced_common": False,
        },
        "next_required": [
            "complete message-level service simulator",
            "reduced-horizon full-transition exhaustive equivalence",
            "target-blind action menu and static/planner optimizer closure",
            "development-only runtime and variance pilot",
        ],
        "formal_business_evaluation_authorized": False,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0,
        "confirmation_accesses": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(
        json.dumps(
            kernel_preflight_summary(load_contract(args.contract)),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
