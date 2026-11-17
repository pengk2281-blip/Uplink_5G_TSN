"""Minimal analytic feasibility diagnostic for the JF-R20-VQ mainline.

This module intentionally does not sample traffic or evaluate a controller.  It
derives a necessary service-capacity upper bound from the registered resource
ledger, checks it against the registered mixed-flow counts and service target,
and records which VQ quantities are causally observable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable

from r20_6g_tsn.research.jf_r20_vq_stagea_preflight_v1_1 import (
    load_contract as load_adapter_contract,
)
from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import (
    load_contract as load_service_contract,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PACKAGE_ROOT / "configs" / "jf_r20_vq_capacity_contract_observation_diagnostic_v1.json"
)


def load_contract(path: Path = DEFAULT_CONTRACT) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _periodic_arrival_count(service: Dict[str, Any], arrival_periods: int) -> Dict[str, int]:
    ticks_per_period = service["slow_action"]["period_ticks"]
    horizon_ticks = arrival_periods * ticks_per_period
    counts: Dict[str, int] = {}
    for flow in service["periodic_extension"]["flows"]:
        phase = flow["phase_ticks"]
        if phase >= horizon_ticks:
            count = 0
        else:
            count = 1 + (horizon_ticks - 1 - phase) // flow["period_ticks"]
        counts[flow["id"]] = count
    return counts


def diagnostic_summary(
    contract: Dict[str, Any] | None = None,
    adapter: Dict[str, Any] | None = None,
    service: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    contract = load_contract() if contract is None else contract
    adapter = load_adapter_contract() if adapter is None else adapter
    service = load_service_contract() if service is None else service

    horizon = contract["horizon"]
    arrival_periods = horizon["arrival_periods"]
    total_periods = arrival_periods + horizon["generous_drain_periods"]
    resource = service["resource_and_packing"]
    cb_cost = contract["capacity_assumptions"]["minimum_cb_prb_symbols"]
    scalar_tb_cap = (
        resource["period_budget_prb_symbols"] - cb_cost
    ) // resource["data_tb_prb_symbols"]
    geometry_tb_cap = (
        adapter["resource_adapter"]["data_lanes_per_window"]
        * adapter["resource_adapter"]["data_windows_per_ms"]
    )
    tb_per_period = min(scalar_tb_cap, geometry_tb_cap)
    total_tb_upper = total_periods * tb_per_period

    periodic_by_flow = _periodic_arrival_count(service, arrival_periods)
    periodic_messages = sum(periodic_by_flow.values())
    periodic_tb_demand = math.ceil(
        service["periodic_extension"]["payload_bytes"]
        / adapter["resource_adapter"]["data_unit"]["useful_fragment_bytes"]
    )
    periodic_tb_required = periodic_messages * periodic_tb_demand
    event_tb_after_periodic = max(0, total_tb_upper - periodic_tb_required)

    event_rows = []
    for event_tb_demand in contract["contract_check"]["event_payload_tb_demands"]:
        event_messages = event_tb_after_periodic // event_tb_demand
        event_rows.append(
            {
                "event_tb_demand": event_tb_demand,
                "event_payload_bytes_range": [
                    1 + (event_tb_demand - 1)
                    * adapter["resource_adapter"]["data_unit"]["useful_fragment_bytes"],
                    event_tb_demand
                    * adapter["resource_adapter"]["data_unit"]["useful_fragment_bytes"],
                ],
                "max_event_messages_after_all_periodic": event_messages,
                "service_to_light_mean_arrival_ratio": event_messages / 10000,
                "service_to_heavy_mean_arrival_ratio": event_messages / 50000,
            }
        )

    event_only_light_upper = total_tb_upper / 10000
    all_periodic_and_light_event_upper = event_rows[0][
        "service_to_light_mean_arrival_ratio"
    ]
    relative_tolerance = service["protection_and_endpoints"]["maximum_allowed_drop"]

    controls = {
        "capacity_derived_from_registered_fixed_ledger": (
            resource["period_budget_prb_symbols"] == 192
            and resource["data_tb_prb_symbols"] == 24
            and cb_cost > 0
        ),
        "periodic_count_derived_from_registered_phases": periodic_messages == 1500,
        "upper_bound_ignores_losses_and_is_therefore_generous": contract[
            "capacity_assumptions"
        ]["ignore_access_collision_detection_data_failure_cqf_and_deadline_losses"],
        "simulator_truth_is_not_online_observation": (
            contract["observation_check"]["allow_simulator_true_arrivals_for_evaluation_only"]
            and not contract["observation_check"][
                "allow_online_true_unreported_arrival_count"
            ]
        ),
        "no_scientific_controller_execution": all(
            value == 0 for value in contract["execution_bounds"].values()
        ),
    }
    assert all(controls.values())

    return {
        "status": "CAPACITY_ENVELOPE_CLOSED__ABSOLUTE_VQ_TARGETS_UNREGISTERED",
        "controls": controls,
        "capacity": {
            "positive_cb_cost_prb_symbols": cb_cost,
            "scalar_tb_cap_per_period": scalar_tb_cap,
            "geometry_tb_cap_per_period": geometry_tb_cap,
            "necessary_tb_cap_per_period": tb_per_period,
            "arrival_periods": arrival_periods,
            "generous_drain_periods": horizon["generous_drain_periods"],
            "total_tb_upper_bound": total_tb_upper,
            "qualification": "Necessary upper bound; access, decoding, CQF, deadline, and retransmission losses are ignored.",
        },
        "mixed_flow_demand": {
            "periodic_messages_by_flow": periodic_by_flow,
            "periodic_messages": periodic_messages,
            "periodic_tb_demand_per_message": periodic_tb_demand,
            "periodic_tb_required_if_all_timely": periodic_tb_required,
            "event_tb_budget_after_all_periodic": event_tb_after_periodic,
            "event_capacity_rows": event_rows,
        },
        "contract": {
            "registered_relative_class_protection_tolerance": relative_tolerance,
            "registered_protection_semantics": "candidate class timely-rate minus optimized-static class timely-rate must be at least -0.001",
            "absolute_timely_rate_target": None,
            "event_only_light_service_to_mean_arrival_upper": event_only_light_upper,
            "all_periodic_plus_one_tb_light_event_upper": all_periodic_and_light_event_upper,
            "absolute_contract_feasibility": "not_evaluable_until_rho_is_registered",
            "interpretation": "The four-symbol slice is necessarily overloaded for high all-arrival service fractions, but 0.001 is a relative no-harm tolerance against optimized static, not an absolute 99.9% SLA. Capacity alone therefore does not invalidate the registered E1 comparison.",
        },
        "observation": {
            "ground_truth_event_arrivals": "evaluation_only",
            "online_true_unreported_arrivals": "unavailable",
            "previous_period_cb_idle_singleton_collision": "public_after_kernel_repair",
            "cb_feedback_qualification": "inherited_Joint_Flow_research_observation_not_verified_generic_Rel20_telemetry",
            "previous_period_reports_and_ack_nack": "public_after_kernel_repair",
            "complete_timely_deliveries": "public",
            "exact_arrival_based_vq": "not_causally_implementable_without_new_delayed-report_contract",
            "admissible_next_vq": "estimated contract debt driven by preregistered public-feedback arrival belief; report estimator error separately",
            "configuration_lead_time_semantics": "unclosed",
        },
        "decision": {
            "formal_controller_probe_authorized": False,
            "next_step": "Keep the Rel-20 two-stage main arm, derive the capacity envelope over source-valid TDD UL-symbol configurations, and preregister the actual VQ service targets rho plus estimated-debt and configuration-lead semantics. Do not infer an absolute 99.9% SLA from the relative 0.001 comparison tolerance.",
        },
        **contract["execution_bounds"],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = diagnostic_summary(load_contract(args.contract))
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
