"""Target-blind lower bound on the v1.4 sparse reachable-state count."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

from r20_6g_tsn.research.jf_r20_vq_stagea_certified_tail_v1_4 import (
    load_contract,
    validate_contract,
)


def sparse_scale_summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    validate_contract(contract)
    cutoff = contract["certified_tail"]["cutoff_inclusive"]
    preflight = contract["sparse_state_preflight"]

    # At the period-4 decision instant, a 5 ms class can have five live arrival
    # cohorts.  Choose 2..K arrivals in the first cohort and 0..K in each later
    # cohort.  In every prior CB, the positive-probability branch where all live
    # messages choose the same unit creates no singleton and retains all of them.
    # Hence every such deadline-age vector is reachable with positive probability.
    first_cohort_choices = cutoff - 1  # 2..K inclusive
    later_cohort_choices = cutoff + 1  # 0..K inclusive
    live_age_bins = 5
    reachable_state_lower_bound = first_cohort_choices * later_cohort_choices ** (
        live_age_bins - 1
    )
    memory_lower_bound = (
        reachable_state_lower_bound * preflight["minimum_state_bytes_for_lower_bound"]
    )
    state_cap = preflight["maximum_materialized_states"]
    memory_cap = preflight["maximum_estimated_memory_bytes"]

    assert reachable_state_lower_bound > state_cap
    assert memory_lower_bound > memory_cap
    return {
        "status": preflight["if_any_lower_bound_exceeds_cap"],
        "witness": {
            "event_deadline_ms": 5,
            "decision_instant": "after arrivals and before CB in period 4",
            "cutoff_inclusive": cutoff,
            "first_cohort_count_support": [2, cutoff],
            "later_cohort_count_support": [0, cutoff],
            "live_deadline_age_bins": live_age_bins,
            "positive_probability_retention_branch": (
                "all currently live unreported messages choose one common CB unit in every prior period"
            ),
            "reachable_unreported_age_vector_lower_bound": reachable_state_lower_bound,
            "formula": "(K-1)*(K+1)^4",
        },
        "registered_caps": {
            "maximum_materialized_states": state_cap,
            "maximum_estimated_memory_bytes": memory_cap,
            "wall_clock_cap_seconds": preflight["wall_clock_cap_seconds"],
        },
        "minimum_storage_lower_bound": {
            "bytes_per_state": preflight["minimum_state_bytes_for_lower_bound"],
            "bytes": memory_lower_bound,
            "gib": memory_lower_bound / 2**30,
            "excludes": "probabilities, hash-table overhead, transitions, data/recovery/reassembly/CQF state and other event classes",
        },
        "decision": {
            "materialize_sparse_kernel": False,
            "formal_stage_a_executed": False,
            "exact_finite_state_route_continues": False,
            "next_method_if_authorized": "paired Monte Carlo E1 value probe with confidence intervals and certified Poisson-tail disclosure",
        },
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    contract = load_contract(args.contract) if args.contract else load_contract()
    print(json.dumps(sparse_scale_summary(contract), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
