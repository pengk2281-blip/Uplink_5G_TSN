"""Read-only contract audit before building the channel-aware formal runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_SRS = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_inf_srs_contract_v1.json"
DEFAULT_LEDGER = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_INTEGRATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_message_integration_preflight_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_formal_runner_contract_audit_v1/results.json"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run(
    protocol_path: Path = DEFAULT_PROTOCOL,
    srs_path: Path = DEFAULT_SRS,
    ledger_path: Path = DEFAULT_LEDGER,
    recurrent_path: Path = DEFAULT_RECURRENT,
    integration_path: Path = DEFAULT_INTEGRATION,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    protocol = load(protocol_path)
    srs = load(srs_path)
    ledger = load(ledger_path)
    recurrent = load(recurrent_path)
    integration = load(integration_path)

    online_visible = protocol["channel_and_observation"]["online_visible"]
    beta = next(
        row for row in recurrent["fixed_model"]["arrival_families"]
        if row["id"] == protocol["frozen_problem"]["primary_arrival_family"]
    )
    srs_contract = srs["srs_contract"]
    srs_ledger = ledger["srs_ledger"]
    technical = integration["technical_fixture"]

    available = {
        "massive_event_population_is_explicit": int(beta["population"]) == 10000,
        "controller_requires_reported_ue_or_flow_srs": any(
            "reported UE or periodic flow" in item for item in online_visible
        ),
        "one_srs_occasion_per_ms_is_charged": (
            float(srs_ledger["primary_period_ms"]) == 1.0
            and int(srs_ledger["symbols_per_occasion"]) == 1
            and int(srs_ledger["sounding_prbs"]) == 48
        ),
        "srs_age_and_future_exclusion_are_defined": (
            bool(srs_contract["timestamp_and_age_visible"])
            and "future channel realization" in srs_contract["online_forbidden"]
        ),
        "technical_fixture_is_not_a_business_population_contract": (
            "Synthetic" in technical["qualification"]
        ),
    }
    missing = {
        "users_or_orthogonal_resources_per_srs_occasion": "missing",
        "reported_ue_srs_eligibility_and_selection_rule": "missing",
        "first_srs_time_for_a_newly_reported_event": "missing",
        "fallback_for_reported_ue_without_a_completed_srs": "missing",
        "srs_overflow_or_rotation_rule": "missing",
        "stable_event_ue_identity_across_access_data_and_retry": "missing",
        "proof_that_fixed_one_occasion_overhead_covers_the_selected_ue_set": "missing",
    }
    recoverable_bindings = {
        "cb_window_ticks": [13168, 15360],
        "response_delay_ticks": int(recurrent["fixed_model"]["response_delay_ticks"]),
        "access_cell": protocol["frozen_problem"]["access_cell"],
        "payload_bytes_profile_override": 32,
        "qualification": (
            "these coordinates exist in frozen parents but must be copied into the formal "
            "runner authorization; they do not resolve SRS population accounting"
        ),
    }
    checks = {
        **available,
        "all_formal_srs_population_fields_are_closed": not missing,
        "business_or_training_accessed": False,
    }
    result = {
        "schema": "jf-r20-channel-aware-formal-runner-contract-audit-v1",
        "decision": "BLOCK_LOCKED_FORMAL_RUNNER_PREFLIGHT__SRS_POPULATION_AND_ELIGIBILITY_CONTRACT_REQUIRED",
        "scope": "read-only contract completeness audit; no business replay, endpoint or training",
        "checks": checks,
        "primary_conflict": {
            "demand_side": "Beta-10000 plus four periodic flows and potentially persistent reported backlog",
            "observation_side": "per-reported-UE or per-flow last-completed SRS estimate",
            "resource_side": "one fixed 48-PRB one-symbol SRS occasion per 1 ms is charged",
            "unclosed_link": "the number and selection of UEs represented by that occasion are not defined",
        },
        "missing_contract_fields": missing,
        "recoverable_parent_bindings": recoverable_bindings,
        "technical_fixture_boundary": {
            "ue_population_per_pool": int(technical["ue_population_per_pool"]),
            "qualification": technical["qualification"],
            "cannot_be_promoted_to_formal_srs_capacity": True,
        },
        "execution": {
            "business_replays": 0,
            "business_endpoint_reads": 0,
            "development_probe_control_tape_accesses": 0,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
        "next": (
            "source-close a finite reported-UE SRS multiplexing, eligibility, first-measurement "
            "and fallback contract, or replace per-UE SRS with a prospectively justified aggregate "
            "observation; then rebuild the locked-runner preflight"
        ),
    }
    if not all(available.values()):
        raise AssertionError(f"the expected parent evidence was not found: {available}")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--srs", type=Path, default=DEFAULT_SRS)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--recurrent", type=Path, default=DEFAULT_RECURRENT)
    parser.add_argument("--integration", type=Path, default=DEFAULT_INTEGRATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    result = run(args.protocol, args.srs, args.ledger, args.recurrent, args.integration, args.output)
    print(json.dumps({
        "decision": result["decision"],
        "missing_contract_fields": list(result["missing_contract_fields"]),
        "execution": result["execution"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
