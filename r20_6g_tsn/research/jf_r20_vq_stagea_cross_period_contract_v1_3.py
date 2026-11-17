"""Validation and target-blind state schema for the Stage A v1.3 contract."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_stagea_cross_period_contract_v1_3.json"
)


@dataclass(frozen=True)
class TargetBlindStateShape:
    periodic_phase_count: int
    unreported_event_age_bins: int
    reported_event_age_bins: int
    recovery_age_bins: int
    gateway_age_bins: int
    cqf_hop_classes: int
    cqf_phase_classes_per_deadline: int


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def target_blind_state_shape(contract: Dict[str, Any]) -> TargetBlindStateShape:
    horizon = contract["time_and_horizon"]
    maximum_age_bins = horizon["maximum_event_deadline_periods"]
    return TargetBlindStateShape(
        periodic_phase_count=4,
        unreported_event_age_bins=maximum_age_bins,
        reported_event_age_bins=maximum_age_bins,
        recovery_age_bins=maximum_age_bins,
        gateway_age_bins=maximum_age_bins,
        cqf_hop_classes=6,
        cqf_phase_classes_per_deadline=3,
    )


def validate_contract(contract: Dict[str, Any]) -> Tuple[str, ...]:
    checks = []
    horizon = contract["time_and_horizon"]
    decision = contract["decision_evolution"]
    access = contract["event_access_queue"]
    queues = contract["data_and_cqf_queues"]
    policies = contract["comparison_policies"]
    exact = contract["exactness_and_budget"]
    gates = contract["unchanged_gates"]
    execution = contract["execution"]

    assert horizon["decision_period_ticks"] == 30720
    assert horizon["total_evaluation_periods"] == (
        horizon["arrival_periods"] + horizon["drain_periods"]
    )
    assert horizon["drain_periods"] >= horizon["maximum_event_deadline_periods"]
    assert not horizon["new_arrivals_during_drain"]
    assert horizon["radio_profile"] == "retain registered 30 kHz primary profile"
    checks.append("horizon_and_30khz_profile_close")

    assert "every 1 ms period" in decision["decision_time"]
    assert "two P/E/R data windows only" in decision["action_effect"]
    assert "carry to the next period" in decision["state_carry"]
    assert len(decision["period_order"]) == 6
    checks.append("per_period_action_and_cross_period_state_close")

    assert "once" in access["attempt"]
    assert "same message and packet id" in access["failure"]
    assert "two-attempt limit applies to data TBs" in access["access_attempt_limit"]
    assert "exchangeable" in access["shared_signature_membership"]
    checks.append("failed_access_retry_and_identity_close")

    assert "no batch isolation" in queues["overlap"]
    assert "fully reassembled" in queues["endpoint"]
    checks.append("overlapping_queue_and_complete_endpoint_close")

    static = policies["optimized_static"]
    oracle = policies["state_oracle"]
    assert "four-entry action calendar" in static["form"]
    assert "deterministic phase" in static["information"]
    assert "current period's realized new event-active count" in oracle["extra_information"]
    assert "future arrivals" in oracle["forbidden"]
    checks.append("static_phase_fairness_and_oracle_information_close")

    assert exact["formal_method"].startswith("exact finite-state")
    assert not exact["monte_carlo_fallback"]
    assert exact["formal_wall_clock_cap_seconds"] == 1200
    assert exact["if_not_finite_or_not_within_budget"] == "E1A_INCOMPLETE_BUDGET"
    checks.append("exactness_and_budget_stop_close")

    assert gates["maximum_allowed_class_drop"] == 0.001
    assert gates["absolute_miss_reduction_gate"] == 0.005
    assert gates["relative_miss_reduction_gate"] == 0.10
    assert gates["stage_b_closed"] and gates["rl_closed"]
    assert gates["training_updates"] == gates["optimizer_constructions"] == 0
    checks.append("scientific_gates_and_learning_closure_preserved")

    assert execution["target_blind_kernel_preflight_authorized"]
    assert not execution["formal_stage_a_executed"]
    assert execution["business_objectives_evaluated"] == 0
    assert execution["controllers_evaluated"] == 0
    checks.append("only_target_blind_kernel_preflight_authorized")
    return tuple(checks)


def summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": contract["status"],
        "checks": validate_contract(contract),
        "target_blind_state_shape": asdict(target_blind_state_shape(contract)),
        "cross_period_choices": {
            "decision_each_period": True,
            "carry_all_live_queues": True,
            "retry_failed_access_until_endpoint_infeasible": True,
            "optimized_static_four_phase_calendar": True,
            "oracle_current_active_count_only": True,
            "oracle_future_information": False,
            "monte_carlo_fallback": False,
        },
        "target_blind_kernel_preflight_authorized": True,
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
