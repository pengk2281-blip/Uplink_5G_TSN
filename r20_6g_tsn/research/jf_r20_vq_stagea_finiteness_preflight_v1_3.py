"""Target-blind finiteness preflight for the Stage A v1.3 transition kernel.

This module evaluates no business objective and no controller.  It asks only
whether the registered independent-Poisson arrivals plus retained failed
access can be represented by the contract's required *finite* exact state
space using the stated lossless-overflow rule.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable

from r20_6g_tsn.research.jf_r20_vq_stagea_cross_period_contract_v1_3 import (
    load_contract as load_cross_period_contract,
    validate_contract as validate_cross_period_contract,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import (
    load_contract as load_service_contract,
    validate_contract as validate_service_contract,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def expected_singletons(active: int, units: int) -> Fraction:
    """Exact E[S|N=active] for uniform occupancy of ``units`` bins."""

    if active < 0 or units < 1:
        raise ValueError("invalid occupancy coordinates")
    if active == 0:
        return Fraction(0)
    return Fraction(active * (units - 1) ** (active - 1), units ** (active - 1))


def all_in_one_unit_probability(active: int, units: int) -> Fraction:
    """A positive lower bound on retaining all messages after the CB.

    For active>=2, if all messages choose the same one of ``units`` bins, no
    singleton exists.  The event has probability units / units**active.
    Detection therefore cannot remove any message on this event.
    """

    if active < 2 or units < 1:
        raise ValueError("the collision witness needs active>=2 and units>=1")
    return Fraction(1, units ** (active - 1))


def adjacent_counts_have_distinct_future_effect(active: int, units: int) -> bool:
    """For active>=units, the expected singleton count is strictly decreasing."""

    if active < units or units < 2:
        raise ValueError("strict-tail witness needs active>=units>=2")
    return expected_singletons(active + 1, units) < expected_singletons(active, units)


def finiteness_summary(
    service: Dict[str, Any], cross_period: Dict[str, Any], witness_units: int = 12
) -> Dict[str, Any]:
    validate_service_contract(service)
    validate_cross_period_contract(cross_period)
    poisson = service["arrival_process"]["poisson"]
    access = cross_period["event_access_queue"]
    exactness = cross_period["exactness_and_budget"]

    assert poisson["count_model"].startswith("independent Poisson")
    assert "same message and packet id" in access["failure"]
    assert exactness["formal_method"].startswith("exact finite-state")
    assert "guaranteed misses with identical future action effects" in exactness["aggregation_rule"]

    tail_start = witness_units
    examples = []
    for active in range(tail_start, tail_start + 4):
        examples.append({
            "active": active,
            "positive_probability_retain_all_lower_bound": str(
                all_in_one_unit_probability(active, witness_units)
            ),
            "expected_singletons_next_attempt": str(
                expected_singletons(active, witness_units)
            ),
        })

    assert all(
        adjacent_counts_have_distinct_future_effect(active, witness_units)
        for active in range(tail_start, tail_start + 3)
    )

    return {
        "status": "E1A_INCOMPLETE_BUDGET__UNBOUNDED_POISSON_RETRY_STATE",
        "registered_conflict": {
            "arrival_support": "Poisson(lambda) has positive probability for every nonnegative integer count",
            "retry_support": "for every n>=2, all n messages choose one CB unit with positive probability and all n remain unreported",
            "future_action_effect": "for fixed g>=2 and n>=g, E[singletons|n,g] is strictly decreasing in n",
            "lossless_cap_possible": False,
            "reason": (
                "No finite overflow cap can merge every sufficiently large unreported count while "
                "preserving identical future CB transition probabilities."
            ),
        },
        "exact_witness": {
            "g": witness_units,
            "tail_examples": examples,
            "strict_tail_identity": (
                "E[S|n+1,g]/E[S|n,g] = ((n+1)/n)*((g-1)/g) < 1 for n>=g"
            ),
        },
        "scope": {
            "applies_to": "registered independent-Poisson branch with retained failed access",
            "does_not_close": "finite-total Beta-multinomial branch or a future bounded/approximated arrival contract",
            "business_objectives_evaluated": 0,
            "controllers_evaluated": 0,
            "training_updates": 0,
            "optimizer_constructions": 0,
        },
        "decision": {
            "implement_full_finite_state_kernel_now": False,
            "formal_stage_a_executed": False,
            "next_requires_successor_contract": True,
            "acceptable_successor_families": [
                "finite-population arrival process with source-consistent semantics",
                "pre-registered approximation error/tail tolerance replacing exactness",
                "proved exact analytic countable-state closure",
            ],
            "forbidden_shortcuts": [
                "silent Poisson truncation",
                "dropping retained colliders from future CB attempts",
                "Monte Carlo relabeled as exact propagation",
                "changing arrival law according to desired oracle gap",
            ],
        },
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--witness-units", type=int, default=12)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = finiteness_summary(
        load_service_contract(), load_cross_period_contract(), args.witness_units
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
