"""Validation helpers for the Stage A paired-Monte-Carlo v1.5 contract.

This module validates permissions, estimator identity and claim discipline.  It
does not evaluate a business endpoint, build a controller, or optimize a
policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_stagea_paired_mc_contract_v1_5.json"
)


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def validate_contract(contract: Dict[str, Any]) -> Tuple[str, ...]:
    checks = []
    model = contract["unchanged_model"]
    tape = contract["random_tape"]
    roles = contract["policy_roles"]
    closure = contract["optimizer_closure"]
    split = contract["development_and_evaluation"]
    inference = contract["inference"]
    rules = contract["decision_rules"]
    execution = contract["execution"]

    assert model["radio_profile"] == "30 kHz primary profile"
    assert "1000 arrival periods plus 5 drain periods" == model["periods"]
    assert "no simulation truncation" in model["arrivals"]
    assert "strict CQF boundary" in model["service"]
    assert "external error envelope only" in model["tail_certificate"]
    checks.append("v1_1_to_v1_4_scientific_model_preserved")

    required_keys = {
        "arrival",
        "access_choice",
        "singleton_detection",
        "data_tb",
        "other_exogenous",
    }
    assert set(tape["keys"]) == required_keys
    assert "same base uniform" in tape["action_dependent_mapping"]
    assert "global mutable RNG" in tape["forbidden"]
    assert "endogenous feedback" in tape["forbidden"]
    checks.append("action_independent_keyed_crn_and_endogenous_state_rule_close")

    static = roles["development_optimized_static"]
    causal = roles["causal_state_aware_planner"]
    demand_oracle = roles["registered_current_demand_oracle"]
    upper = roles["noncausal_information_upper_bound"]
    assert "four-entry calendar" in static["form"]
    assert "strongest-found static" in static["claim_limit"]
    assert "future realized arrivals" in causal["forbidden"]
    assert "not RL evidence" in causal["role"]
    assert "v1.3 extra information" in demand_oracle["information"]
    assert "no future arrivals" in demand_oracle["information"]
    assert "must not be called causal deployment performance" in demand_oracle["role"]
    assert "screening upper bound" in upper["role"]
    assert "never a deployable controller" in upper["role"]
    checks.append("static_causal_and_noncausal_roles_not_conflated")

    assert closure["required_before_business_evaluation"]
    assert "target-blind" in closure["action_menu"]
    assert "not globally optimized unless certified" in closure["static_requirement"]
    assert closure["unresolved_positive_result_rule"].startswith(
        "if a positive gap"
    )
    checks.append("baseline_optimization_uncertainty_cannot_be_promoted_to_pass")

    assert "disjoint immutable episode keys" in split["evaluation"]
    assert "exhaustive labelled-message enumeration" in split["reduced_exact_check"]
    assert "minimum 256" in split["sample_size"]
    assert "maximum constrained by 1200 seconds and 4096" in split["sample_size"]
    assert split["confirmation_accesses_before_full_preflight"] == 0
    checks.append("development_evaluation_split_and_budget_close")

    assert inference["unit"].startswith("independent episode")
    assert "correlated cluster" in inference["unit"]
    assert inference["planned_looks"] == [256, 512, 1024, 2048, 4096]
    assert "simultaneous Bonferroni" in inference["interval"]
    assert "every required simultaneous interval" in inference["early_stop"]
    assert "message-iid standard errors" in inference["forbidden"]
    checks.append("clustered_inference_and_repeated_look_control_close")

    assert rules["absolute_miss_reduction_gate"] == 0.005
    assert rules["relative_miss_reduction_gate"] == 0.10
    assert rules["maximum_allowed_class_drop"] == 0.001
    assert rules["adjacent_discrete_classes_required"] == 2
    assert rules["continuous_probability_interval_required"]
    assert "successor Stage B" in rules["stage_b_on_causal_pass"]
    checks.append("scientific_gates_preserved_without_rl_admission")

    assert execution["protocol_validation_authorized"]
    assert execution["common_random_kernel_preflight_authorized"]
    assert not execution["formal_business_evaluation_authorized"]
    assert execution["stage_b_closed"] and execution["rl_closed"]
    assert execution["business_objectives_evaluated"] == 0
    assert execution["controllers_evaluated"] == 0
    assert execution["training_updates"] == 0
    assert execution["optimizer_constructions"] == 0
    assert execution["confirmation_accesses"] == 0
    checks.append("only_protocol_and_common_random_preflight_authorized")
    return tuple(checks)


def summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": contract["status"],
        "checks": list(validate_contract(contract)),
        "policy_identities": list(contract["policy_roles"]),
        "planned_looks": contract["inference"]["planned_looks"],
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
    print(json.dumps(summary(load_contract(args.contract)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
