"""Validate the certified Poisson-tail Stage A successor contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

from scipy.stats import poisson


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_stagea_certified_tail_contract_v1_4.json"
)


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def certified_bounds(lam: float, cutoff: int, periods: int) -> Dict[str, float]:
    if lam <= 0 or cutoff < 0 or periods < 1:
        raise ValueError("invalid certified-tail coordinates")
    tail = float(poisson.sf(cutoff, lam))
    tail_first_moment = float(lam * poisson.sf(cutoff - 1, lam))
    session_union = min(1.0, periods * tail)
    # For an arrival-weighted [0,1] endpoint, a tail period may alter the
    # whole session.  Union expansion gives a deliberately conservative bound
    # on expected affected arrivals divided by E[total arrivals].
    arrival_weighted_policy = tail_first_moment / lam + (periods - 1) * tail
    return {
        "single_period_tail_probability": tail,
        "session_union_probability_upper_bound": session_union,
        "tail_first_moment": tail_first_moment,
        "arrival_weighted_single_policy_error_upper_bound": arrival_weighted_policy,
        "arrival_weighted_two_policy_gap_error_upper_bound": 2.0 * arrival_weighted_policy,
    }


def validate_contract(contract: Dict[str, Any]) -> Tuple[str, ...]:
    model = contract["unchanged_scientific_model"]
    tail = contract["certified_tail"]
    rules = contract["decision_rules"]
    preflight = contract["sparse_state_preflight"]
    execution = contract["execution"]
    calculated = certified_bounds(
        model["maximum_lambda"], tail["cutoff_inclusive"], model["arrival_periods"]
    )
    checks = []

    assert model["poisson_arrivals"].startswith("independent Poisson")
    assert model["maximum_lambda"] == 50
    assert model["arrival_periods"] == 1000
    assert tail["cutoff_inclusive"] == 99
    checks.append("published_poisson_body_preserved")

    mappings = {
        "single_period_tail_probability_at_lambda_50": "single_period_tail_probability",
        "session_union_probability_upper_bound": "session_union_probability_upper_bound",
        "tail_first_moment_at_lambda_50": "tail_first_moment",
        "arrival_weighted_single_policy_error_upper_bound": "arrival_weighted_single_policy_error_upper_bound",
        "arrival_weighted_two_policy_gap_error_upper_bound": "arrival_weighted_two_policy_gap_error_upper_bound",
    }
    for registered, computed in mappings.items():
        assert abs(tail[registered] - calculated[computed]) <= 1e-20
    checks.append("poisson_tail_and_first_moment_recomputed")

    gap_bound = tail["arrival_weighted_two_policy_gap_error_upper_bound"]
    assert gap_bound < rules["primary_gate_absolute"]
    assert gap_bound < rules["class_protection_tolerance"]
    assert rules["pass_only_if_entire_interval_passes"]
    assert rules["stop_only_if_entire_interval_fails"]
    checks.append("tail_error_below_registered_scientific_gates")

    assert "never relabeled as N=99 or deleted" in tail["proof_rule"]
    assert rules["otherwise"] == "E1A_INDETERMINATE_TAIL_BOUND"
    checks.append("tail_retained_as_certified_interval_not_silent_truncation")

    assert preflight["authorized"]
    assert preflight["business_objectives_evaluated"] == 0
    assert preflight["controllers_evaluated"] == 0
    assert preflight["wall_clock_cap_seconds"] == 120
    assert not execution["formal_stage_a_executed"]
    checks.append("only_target_blind_sparse_scale_preflight_authorized")

    assert execution["training_updates"] == 0
    assert execution["optimizer_constructions"] == 0
    assert execution["confirmation_accesses"] == 0
    checks.append("learning_and_confirmation_remain_closed")
    return tuple(checks)


def summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    model = contract["unchanged_scientific_model"]
    tail = contract["certified_tail"]
    return {
        "status": contract["status"],
        "checks": validate_contract(contract),
        "recomputed_bounds": certified_bounds(
            model["maximum_lambda"], tail["cutoff_inclusive"], model["arrival_periods"]
        ),
        "tail_is_not_discarded_or_capped_to_K": True,
        "sparse_state_scale_preflight_authorized": True,
        "formal_stage_a_executed": False,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(json.dumps(summary(load_contract(args.contract)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
