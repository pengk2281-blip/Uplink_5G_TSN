"""Independent technical entry audit for the channel-aware profile E1.

The audit uses forced radio branch controls and synthetic VQ arithmetic cases.
It never computes a business endpoint or opens a registered business tape.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Mapping

from r20_6g_tsn.research import jf_r20_channel_aware_profile_message_integration_v1 as INTEGRATION


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_AUDIT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_entry_audit_v1.json"
DEFAULT_INTEGRATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_message_integration_preflight_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
DEFAULT_COST = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_comparator_cost_v1/results.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_entry_audit_v1/results.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def vq_step(debt: float, rho: float, eligible_arrivals: int, timely_deliveries: int) -> float:
    if debt < 0.0 or not 0.0 <= rho <= 1.0:
        raise ValueError("invalid VQ debt or target")
    if eligible_arrivals < 0 or timely_deliveries < 0:
        raise ValueError("VQ arrivals and deliveries must be nonnegative")
    return max(0.0, debt + rho * eligible_arrivals - timely_deliveries)


def _forced_trace(
    probability: float,
    protocol: Mapping,
    integration: Mapping,
    link: Mapping,
    separability: Mapping,
    epochs: int,
) -> dict:
    original = INTEGRATION.tb_success
    try:
        INTEGRATION.tb_success = lambda *_args, **_kwargs: probability
        return INTEGRATION.run_trace(protocol, integration, link, separability, epochs)
    finally:
        INTEGRATION.tb_success = original


def run(
    protocol_path: Path = DEFAULT_PROTOCOL,
    audit_path: Path = DEFAULT_AUDIT,
    integration_path: Path = DEFAULT_INTEGRATION,
    link_path: Path = DEFAULT_LINK,
    separability_path: Path = DEFAULT_SEPARABILITY,
    cost_path: Path = DEFAULT_COST,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict:
    protocol = load(protocol_path)
    audit = load(audit_path)
    integration = load(integration_path)
    link = load(link_path)
    separability = load(separability_path)
    cost = load(cost_path)
    forced = audit["forced_radio_controls"]
    epochs = int(forced["epochs"])

    all_success = _forced_trace(
        float(forced["all_success_probability"]), protocol, integration, link, separability, epochs
    )
    all_failure = _forced_trace(
        float(forced["all_failure_probability"]), protocol, integration, link, separability, epochs
    )

    decisions = [tuple(item) for item in all_success["decision_action_prefix"]]
    applied = [tuple(item) for item in all_success["applied_action_prefix"]]
    bootstrap = tuple(integration["technical_fixture"]["bootstrap_action"])
    action_lead = bool(applied) and applied[0] == bootstrap and all(
        applied[index] == decisions[index - 1] for index in range(1, len(applied))
    )

    vq_rows = []
    for case in audit["vq_arithmetic_cases"]:
        observed = vq_step(
            float(case["debt"]),
            float(case["rho"]),
            int(case["eligible_arrivals"]),
            int(case["timely_deliveries"]),
        )
        vq_rows.append({
            "id": case["id"],
            "observed_next": observed,
            "expected_next": float(case["expected_next"]),
            "matches": math.isclose(observed, float(case["expected_next"]), abs_tol=1e-12),
        })

    split = protocol["data_split_and_gates"]
    namespaces = (
        split["development_namespace"],
        split["beta_probe_namespace"],
        split["poisson_control_namespace"],
    )
    tape_sets = (
        set(split["development_tapes"]),
        set(split["beta_probe_tapes"]),
        set(split["poisson_control_tapes"]),
    )
    technical_namespaces = {integration["technical_fixture"]["namespace"], audit["id"]}

    checks = {
        "all_success_maps_every_radio_success_to_gateway_and_cqf": (
            all_success["radio_attempts"] > 0
            and all_success["successful_attempts"] == all_success["radio_attempts"]
            and all_success["gateway_entries"] == all_success["successful_attempts"]
            and all_success["cqf_deliveries_materialized"] == all_success["gateway_entries"]
        ),
        "all_failure_maps_no_radio_attempt_to_gateway_or_cqf": (
            all_failure["radio_attempts"] > 0
            and all_failure["successful_attempts"] == 0
            and all_failure["gateway_entries"] == 0
            and all_failure["cqf_service_records"] == 0
            and all_failure["cqf_deliveries_materialized"] == 0
        ),
        "forced_failure_exercises_retry_and_terminal_failure": (
            all_failure["retries"] > 0 and all_failure["terminal_failed_attempts"] > 0
        ),
        "one_epoch_action_lead_is_exact": action_lead,
        "vq_arithmetic_cases_match": all(row["matches"] for row in vq_rows),
        "vq_event_arrival_is_registered_only": (
            audit["vq_arrival_qualification"]["event"] == "newly registered event demand only"
            and audit["vq_arrival_qualification"]["forbidden"] == "unreported event arrivals"
        ),
        "business_namespaces_are_unique": len(set(namespaces)) == len(namespaces),
        "business_tape_sets_are_pairwise_disjoint": all(
            tape_sets[left].isdisjoint(tape_sets[right])
            for left in range(len(tape_sets))
            for right in range(left + 1, len(tape_sets))
        ),
        "technical_namespaces_are_disjoint_from_business": technical_namespaces.isdisjoint(namespaces),
        "evaluation_and_confirmation_remain_empty": (
            split["evaluation_tapes"] == [] and split["confirmation_tapes"] == []
        ),
        "target_blind_full_cost_gate_previously_passed": (
            cost["decision"]
            == "PASS_COMPARATOR_AMENDMENT_AND_TARGET_BLIND_FULL_COST__BUSINESS_STAGE1_STILL_LOCKED"
        ),
        "no_business_or_training_access": all(value == 0 for value in audit["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise AssertionError(f"entry audit failed: {checks}")

    result = {
        "schema": "jf-r20-channel-aware-profile-entry-audit-v1",
        "decision": "PASS_INDEPENDENT_ENTRY_AUDIT__ELIGIBLE_FOR_SEPARATE_NO_TRAINING_STAGE1_AUTHORIZATION",
        "scientific_scope": "technical entry integrity only; no adaptive, VQ, learning, RL or business value",
        "checks": checks,
        "forced_radio_controls": {
            "all_success": {
                key: all_success[key]
                for key in (
                    "radio_attempts", "successful_attempts", "retries", "gateway_entries",
                    "cqf_service_records", "cqf_deliveries_materialized",
                )
            },
            "all_failure": {
                key: all_failure[key]
                for key in (
                    "radio_attempts", "successful_attempts", "retries", "terminal_failed_attempts",
                    "gateway_entries", "cqf_service_records", "cqf_deliveries_materialized",
                )
            },
        },
        "vq_arithmetic": vq_rows,
        "split_manifest": {
            "namespaces": list(namespaces),
            "tapes": [sorted(items) for items in tape_sets],
            "evaluation_tapes": split["evaluation_tapes"],
            "confirmation_tapes": split["confirmation_tapes"],
        },
        "execution": dict(audit["execution_limits"]),
        "interpretation": {
            "established": "technical entry mappings, causal lead, VQ arithmetic and split isolation are executable and internally consistent",
            "not_established": "no business Stage 1 result, adaptive value, VQ increment, learning value or RL increment",
            "next": "make a separate authorization decision for the frozen no-training business Stage 1; do not unlock VQ Stage 2 or RL training",
        },
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--integration", type=Path, default=DEFAULT_INTEGRATION)
    parser.add_argument("--link", type=Path, default=DEFAULT_LINK)
    parser.add_argument("--separability", type=Path, default=DEFAULT_SEPARABILITY)
    parser.add_argument("--cost", type=Path, default=DEFAULT_COST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    result = run(args.protocol, args.audit, args.integration, args.link, args.separability, args.cost, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
