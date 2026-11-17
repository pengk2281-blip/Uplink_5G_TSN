"""Validation helpers for the JF-R20-VQ Stage A v1.2 service contract."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVICE_CONTRACT = PACKAGE_ROOT / "configs" / "jf_r20_vq_stagea_service_contract_v1_2.json"


def load_contract(path: Path = DEFAULT_SERVICE_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def beta_subframe_probabilities(alpha: int = 3, beta: int = 4, count: int = 1000) -> Tuple[float, ...]:
    if alpha <= 0 or beta <= 0 or count < 2:
        raise ValueError("invalid beta grid")
    coordinates = tuple(index / (count - 1) for index in range(count))
    weights = tuple(x ** (alpha - 1) * (1.0 - x) ** (beta - 1) for x in coordinates)
    mass = sum(weights)
    return tuple(weight / mass for weight in weights)


def periodic_arrivals_by_ms(contract: Dict[str, Any]) -> Tuple[Tuple[str, ...], ...]:
    ticks_per_ms = contract["slow_action"]["period_ticks"]
    horizon = 4 * ticks_per_ms
    result = []
    for tick in range(0, horizon, ticks_per_ms):
        active = []
        for flow in contract["periodic_extension"]["flows"]:
            if tick >= flow["phase_ticks"] and (tick - flow["phase_ticks"]) % flow["period_ticks"] == 0:
                active.append(flow["id"])
        result.append(tuple(active))
    return tuple(result)


def resource_feasible(contract: Dict[str, Any], cb_cost: int, quotas: Tuple[Tuple[int, int, int], ...]) -> bool:
    resource = contract["resource_and_packing"]
    if len(quotas) != resource["data_windows_per_ms"]:
        return False
    if cb_cost < 0 or any(value < 0 for window in quotas for value in window):
        return False
    lane_count = resource["controlled_rbs"] // resource["data_lane_rbs"]
    if any(sum(window) > lane_count for window in quotas):
        return False
    return cb_cost + resource["data_tb_prb_symbols"] * sum(
        value for window in quotas for value in window
    ) <= resource["period_budget_prb_symbols"]


def cqf_frames_per_cycle(contract: Dict[str, Any], payload_bytes: int) -> int:
    if payload_bytes < 1:
        raise ValueError("payload must be positive")
    cqf = contract["cqf_service"]
    wire_bits = 8 * (payload_bytes + 64)
    return min(cqf["per_switch_frame_cap"], cqf["per_cycle_bit_cap"] // wire_bits)


def validate_contract(contract: Dict[str, Any]) -> Tuple[str, ...]:
    checks = []
    arrival = contract["arrival_process"]
    probabilities = beta_subframe_probabilities(
        arrival["beta"]["alpha"], arrival["beta"]["beta"], arrival["episode_subframes"]
    )
    assert math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-12)
    checks.append("beta_multinomial_probabilities_close")

    assert arrival["poisson"]["light_w"] == 10000 / arrival["episode_subframes"]
    assert arrival["poisson"]["heavy_w"] == 50000 / arrival["episode_subframes"]
    checks.append("poisson_means_match_registered_populations")

    assert periodic_arrivals_by_ms(contract) == (
        ("A0", "B0"), ("A1",), ("A0", "B1"), ("A1",)
    )
    checks.append("periodic_four_ms_pattern_closes")

    resource = contract["resource_and_packing"]
    assert resource["period_budget_prb_symbols"] == (
        resource["data_windows_per_ms"]
        * (resource["controlled_rbs"] // resource["data_lane_rbs"])
        * resource["data_tb_prb_symbols"]
    )
    checks.append("shared_resource_ledger_closes")

    assert resource_feasible(contract, 0, ((4, 0, 0), (4, 0, 0)))
    assert not resource_feasible(contract, 24, ((4, 0, 0), (4, 0, 0)))
    assert resource_feasible(contract, 24, ((3, 0, 0), (4, 0, 0)))
    checks.append("cb_cost_displaces_at_least_one_data_tb")

    wireless = contract["wireless_service"]
    assert wireless["max_attempts_per_tb"] == 2
    assert "exact singleton-count distribution" in wireless["access_outcomes_shared_signature"]
    checks.append("exact_occupancy_and_retry_semantics_registered")

    assert cqf_frames_per_cycle(contract, 20) == 3
    assert cqf_frames_per_cycle(contract, 500) == 2
    checks.append("cqf_frame_and_bit_caps_both_active")

    execution = contract["execution"]
    assert not execution["formal_stage_a_executed"]
    assert execution["training_updates"] == 0
    assert execution["optimizer_constructions"] == 0
    checks.append("no_business_execution_or_learning_authorized")
    return tuple(checks)


def summary(contract: Dict[str, Any]) -> Dict[str, Any]:
    probabilities = beta_subframe_probabilities(count=contract["arrival_process"]["episode_subframes"])
    return {
        "status": contract["status"],
        "checks": list(validate_contract(contract)),
        "beta_probability_sum": sum(probabilities),
        "beta_peak_subframe": max(range(len(probabilities)), key=probabilities.__getitem__),
        "periodic_pattern": periodic_arrivals_by_ms(contract),
        "example_cqf_caps": {
            "20_bytes": cqf_frames_per_cycle(contract, 20),
            "500_bytes": cqf_frames_per_cycle(contract, 500)
        },
        "formal_stage_a_executed": False,
        "business_objectives_evaluated": 0,
        "controllers_evaluated": 0,
        "training_updates": 0,
        "optimizer_constructions": 0
    }


def main(argv: Iterable[str] | None = None) -> int:
    del argv
    print(json.dumps(summary(load_contract()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
