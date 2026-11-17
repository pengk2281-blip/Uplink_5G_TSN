"""Target-blind coverage and protocol preflight for the shadow-aware successor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import (
    allocated_bandwidth_hz,
    inf_dl_nlos_path_loss_db,
    receiver_noise_dbm,
    transmit_power_dbm,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    load_floor_curves,
    profile_metadata,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import tb_success


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_e1_successor_contract_v1.json"
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
DEFAULT_SHADOW_GATE = ROOT / "r20_6g_tsn/artifacts/jf_r20_virtual_gateway_shadow_technical_gate_v1/results.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_e1_contract_preflight_v1/results.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _snr_db(link: dict, distance_m: float, shadow_db: float, n_prb: int) -> float:
    radio = link["radio"]
    budget = link["link_budget"]
    bandwidth = allocated_bandwidth_hz(n_prb, radio["subcarrier_spacing_khz"])
    power = transmit_power_dbm(
        "fixed_20mhz_psd_reference",
        budget["ue_max_total_power_dbm"],
        bandwidth,
        radio["channel_bandwidth_mhz"] * 1e6,
    )
    noise = receiver_noise_dbm(
        bandwidth,
        radio["thermal_noise_density_dbm_per_hz"],
        radio["anb_receiver_noise_figure_db"],
    )
    loss = inf_dl_nlos_path_loss_db(distance_m, radio["carrier_frequency_ghz"]) + shadow_db
    received = (
        power
        + budget["ue_and_anb_reference_gain_dbi"]
        - loss
        - budget["implementation_loss_db"]
    )
    return received - noise


def _profile_probabilities(metadata: dict, curves: dict, link: dict, distance: float, shadow: float) -> dict:
    return {
        profile_id: tb_success(
            curves[profile_id],
            _snr_db(link, distance, shadow, int(item["n_prb"])),
            int(item["code_blocks"]),
        )
        for profile_id, item in metadata.items()
    }


def run(
    contract_path: Path = DEFAULT_CONTRACT,
    protocol_path: Path = DEFAULT_PROTOCOL,
    link_path: Path = DEFAULT_LINK,
    separability_path: Path = DEFAULT_SEPARABILITY,
    shadow_gate_path: Path = DEFAULT_SHADOW_GATE,
) -> dict:
    contract = _load(contract_path)
    protocol = _load(protocol_path)
    link = _load(link_path)
    metadata = profile_metadata(_load(separability_path), protocol)
    curves = load_floor_curves(metadata)
    shadow_gate = _load(shadow_gate_path)
    primary = contract["coverage_layers"]["primary_service_informative"]
    anb_x, anb_y = map(float, primary["anb_xy_m"])
    rows = []
    for class_id, manifest in sorted(primary["periodic_ue_manifest"].items()):
        x_m, y_m = map(float, manifest["xy_m"])
        distance = math.hypot(x_m - anb_x, y_m - anb_y)
        probabilities = _profile_probabilities(
            metadata, curves, link, distance, float(manifest["shadow_db"])
        )
        rows.append({
            "class_id": class_id,
            "xy_m": [x_m, y_m],
            "distance_2d_m": distance,
            "shadow_db": float(manifest["shadow_db"]),
            "profile_success": probabilities,
            "service_informative": any(value > 0.0 for value in probabilities.values()),
        })
    stress_shadow = 2.0 * 7.2
    stress = {
        row["class_id"]: _profile_probabilities(
            metadata, curves, link, float(row["distance_2d_m"]), stress_shadow
        )
        for row in rows
    }

    split = contract["prospective_split"]
    namespaces = [item["namespace"] for item in split.values()]
    tapes = [tape for item in split.values() for tape in item["tapes"]]
    stress_tapes = contract["coverage_layers"]["coverage_stress"]["unconditioned_random"]["tapes"]
    checks = {
        "four_periodic_classes_manifested": {row["class_id"] for row in rows} == {"A0", "A1", "B0", "B1"},
        "all_primary_periodic_classes_service_informative": all(row["service_informative"] for row in rows),
        "same_worst_case_geometric_distance": len({round(row["distance_2d_m"], 12) for row in rows}) == 1,
        "primary_is_not_seed_selected": "namespace" not in primary and "tapes" not in primary,
        "stress_is_separate_from_primary_gate": "never pool" in contract["coverage_layers"]["coverage_stress"]["corner_plus_2sigma"],
        "prospective_namespaces_are_distinct": len(namespaces) == len(set(namespaces)),
        "prospective_tapes_are_disjoint": len(tapes) == len(set(tapes)),
        "coverage_stress_tapes_are_disjoint": not set(tapes) & set(stress_tapes),
        "shadow_technical_gate_passed": bool(shadow_gate["passed"]),
        "actual_cqf_not_online": not contract["information_contract"]["deployable_shadow_inputs"] or (
            "actual gateway or switch occupancy" in contract["information_contract"]["forbidden"]
        ),
        "all_execution_counts_zero": all(
            value == 0
            for key, value in contract["execution_limits"].items()
            if key != "hard_wall_clock_seconds_if_later_authorized"
        ),
    }
    passed = all(checks.values())
    return {
        "schema": "jf-r20-shadow-aware-e1-contract-preflight-v1",
        "scope": {
            "business_replays": 0,
            "business_tape_accesses": 0,
            "coverage_stress_tape_accesses": 0,
            "training_updates": 0,
            "method_endpoints_read": 0,
        },
        "primary_periodic_coverage": rows,
        "corner_plus_2sigma_stress": {
            "shadow_db": stress_shadow,
            "profile_success_by_class": stress,
            "interpretation": "coverage-outage sensitivity only; not pooled into the primary method gate",
        },
        "checks": checks,
        "decision": (
            "PASS_TARGET_BLIND_COVERAGE_AND_COMPARATOR_CONTRACT__IMPLEMENTATION_AND_COST_PREFLIGHT_NEXT"
            if passed else "FAIL_TARGET_BLIND_COVERAGE_AND_COMPARATOR_CONTRACT"
        ),
        "passed": passed,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    result = run(args.contract)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

