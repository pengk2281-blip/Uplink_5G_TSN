"""Target-blind audit of the finite SRS population contract."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_srs_population_contract_v1.json"
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_LEDGER = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
DEFAULT_NR_TEXT = ROOT / "r20_6g_tsn/docs/execution_20260930/ts_138211v160400p.txt"
DEFAULT_SIX_GR_TEXT = ROOT / "docs/literature/standards/selected_20260929/38760-1-050_rm.txt"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_srs_population_contract_v1/results.json"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run(
    contract_path: Path = DEFAULT_CONTRACT,
    protocol_path: Path = DEFAULT_PROTOCOL,
    ledger_path: Path = DEFAULT_LEDGER,
    recurrent_path: Path = DEFAULT_RECURRENT,
    nr_text_path: Path = DEFAULT_NR_TEXT,
    six_gr_text_path: Path = DEFAULT_SIX_GR_TEXT,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    contract = load(contract_path)
    protocol = load(protocol_path)
    ledger = load(ledger_path)
    recurrent = load(recurrent_path)
    nr_text = nr_text_path.read_text(encoding="utf-8")
    six_gr_text = six_gr_text_path.read_text(encoding="utf-8")

    mapping = contract["resource_mapping"]
    periodic = contract["periodic_allocation"]
    event = contract["event_allocation"]
    timing = contract["causal_timing"]
    identity = contract["identity_contract"]
    limits = contract["execution_limits"]
    srs_ledger = ledger["srs_ledger"]

    nr_table_has_comb4_12 = re.search(r"2\s+8\s+4\s+12\s+8\s+6", nr_text) is not None
    six_gr_has_comb_start = "combs 2, 4, and 8 is taken as starting point" in six_gr_text
    six_gr_has_multiplexing = all(
        phrase in six_gr_text
        for phrase in ("TDM", "CDM in frequency domains (at least include CS)", "TD-OCC", "FDM")
    )
    beta = next(row for row in recurrent["fixed_model"]["arrival_families"] if row["id"] == "BETA10000")

    periodic_cs = tuple(int(value) for value in periodic["cyclic_shifts"])
    event_cs = tuple(int(value) for value in event["cyclic_shifts"])
    total_entities = int(periodic["reserved_entities_per_occasion"]) + int(
        event["maximum_event_ues_per_occasion"]
    )
    expected_report_tick = int(timing["cb_window_ticks"][1]) + int(timing["response_delay_ticks"])

    checks = {
        "nr_comb4_maximum_12_is_present": nr_table_has_comb4_12,
        "six_gr_comb_starting_point_is_present": six_gr_has_comb_start,
        "six_gr_multiplexing_options_are_present": six_gr_has_multiplexing,
        "ledger_matches_one_48prb_symbol_comb4": (
            int(srs_ledger["sounding_prbs"]) == int(mapping["occasion_prbs"]) == 48
            and int(srs_ledger["symbols_per_occasion"]) == int(mapping["occasion_symbols"]) == 1
            and int(srs_ledger["primary_comb"]) == int(mapping["transmission_comb"]) == 4
        ),
        "cyclic_shifts_are_disjoint_and_complete": (
            not set(periodic_cs).intersection(event_cs)
            and set(periodic_cs + event_cs) == set(range(int(mapping["maximum_cyclic_shifts"])))
        ),
        "finite_capacity_is_not_exceeded": total_entities == int(mapping["maximum_measured_entities_per_occasion"]) == 12,
        "four_periodic_flows_are_explicit": tuple(periodic["entities"]) == ("A0", "A1", "B0", "B1"),
        "massive_population_is_retained_but_not_sounded_wholesale": (
            int(beta["population"]) == 10000
            and int(event["maximum_event_ues_per_occasion"]) == 8
            and bool(event["event_srs_not_reserved_for_unreported_population"])
        ),
        "report_timing_is_derived": expected_report_tick == int(timing["report_public_tick_offset"]) == 17569,
        "new_report_misses_same_epoch_srs": (
            int(timing["report_public_tick_offset"]) - int(timing["srs_symbol_start_tick_offset"])
            == int(timing["new_report_misses_same_epoch_srs_by_ticks"])
            == 1
        ),
        "identities_are_action_independent": bool(identity["message_to_ue_mapping_is_action_independent"]),
        "all_execution_counts_are_zero": all(int(value) == 0 for value in limits.values()),
    }
    if not all(checks.values()):
        raise AssertionError({key: value for key, value in checks.items() if not value})

    result = {
        "schema": "jf-r20-channel-aware-srs-population-contract-v1",
        "decision": "PASS_SOURCE_QUALIFIED_FINITE_SRS_POPULATION_CONTRACT__AUTHORIZE_LOCKED_TECHNICAL_RUNNER_PREFLIGHT_ONLY",
        "checks": checks,
        "resource_summary": {
            "maximum_entities_per_occasion": 12,
            "periodic_reserved": 4,
            "reported_event_budget": 8,
            "unreported_event_budget": 0,
            "same_epoch_new_report_srs": False,
        },
        "scientific_scope": {
            "established": "finite charged SRS population, deterministic eligibility, missing-observation semantics and stable UE identity",
            "not_established": [
                "perfect inter-UE orthogonality under arbitrary channels",
                "business adaptive value",
                "VQ independent increment",
                "learning value",
                "RL increment or necessity"
            ],
        },
        "execution": limits,
        "next": "build a hash-bound locked technical runner preflight that enforces the 4+8 SRS schedule before any business tape access",
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    result = run(contract_path=args.contract, output_path=args.output)
    print(json.dumps({
        "decision": result["decision"],
        "resource_summary": result["resource_summary"],
        "execution": result["execution"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
