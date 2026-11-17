"""Target-blind InF/SRS causal-aging contract preflight (stdlib only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


LIGHT_SPEED_MPS = 299_792_458.0


def bessel_j0(x: float, tolerance: float = 1e-16) -> float:
    """J0 power series; the registered envelope stays in a small stable range."""
    term = 1.0
    total = 1.0
    factor = -(x * x) / 4.0
    for k in range(1, 200):
        term *= factor / (k * k)
        total += term
        if abs(term) <= tolerance * max(1.0, abs(total)):
            return total
    raise ArithmeticError("J0 series did not converge")


def doppler_hz(speed_kmh: float, carrier_ghz: float) -> float:
    return (speed_kmh / 3.6) * (carrier_ghz * 1e9) / LIGHT_SPEED_MPS


def correlation(speed_kmh: float, carrier_ghz: float, age_ms: float) -> float:
    argument = 2.0 * math.pi * doppler_hz(speed_kmh, carrier_ghz) * age_ms / 1000.0
    return bessel_j0(argument)


def run(config_path: Path, output_path: Path | None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    radio = config["common_radio"]
    srs = config["srs_contract"]
    periods = srs["period_ms"]
    period_slots = srs["period_slots"]
    if len(periods) != len(period_slots):
        raise ValueError("SRS period lists differ")
    if any(abs(ms - slots * radio["slot_duration_ms"]) > 1e-12
           for ms, slots in zip(periods, period_slots)):
        raise ValueError("SRS slot and millisecond periods disagree")
    if radio["configuration_lead_epochs"] != 1:
        raise ValueError("this frozen contract requires one-epoch lead")
    lead_ms = radio["control_epoch_ms"] * radio["configuration_lead_epochs"]
    speeds = [radio["mobility_kmh"]["primary"], *radio["mobility_kmh"]["sensitivities"]]
    rows = []
    for speed in sorted(set(speeds)):
        fd = doppler_hz(speed, radio["carrier_frequency_ghz"])
        for slots, period in zip(period_slots, periods):
            min_age = lead_ms
            conservative_max_age = lead_ms + period
            rows.append({
                "speed_kmh": speed,
                "doppler_hz": fd,
                "srs_period_slots": slots,
                "srs_period_ms": period,
                "application_age_interval_ms": [min_age, conservative_max_age],
                "jakes_correlation_at_min_age": correlation(speed, radio["carrier_frequency_ghz"], min_age),
                "jakes_correlation_at_conservative_max_age": correlation(speed, radio["carrier_frequency_ghz"], conservative_max_age),
            })
    geometry = config["geometry"]
    branches = config["scenario_branches"]
    checks = {
        "one_primary_scenario": sum(branch["role"] == "primary" for branch in branches) == 1,
        "primary_is_registered_inf_dl": any(branch["role"] == "primary" and branch["scenario"] == "InF-DL" for branch in branches),
        "common_geometry_within_inf_area_range": 20.0 <= geometry["hall_length_m"] * geometry["hall_width_m"] <= 160000.0,
        "all_branches_use_standard_clutter_classes": all(branch["clutter_density_fraction"] < 0.40 if branch["scenario"] in {"InF-SL", "InF-SH"} else branch["clutter_density_fraction"] >= 0.40 for branch in branches),
        "legal_registered_srs_periods": set(period_slots).issubset({1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 160, 320, 640, 1280, 2560}),
        "causal_one_epoch_lead": lead_ms == 1.0,
        "no_business_or_training": all(value == 0 for value in config["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise ValueError(f"contract check failed: {checks}")
    result = {
        "schema": "jf-r20-channel-aware-inf-srs-preflight-v1",
        "decision": "PASS_INF_SCENARIO_AND_CAUSAL_SRS_AGING_ENVELOPE__BLOCK_REALISTIC_ESTIMATION_AND_LINK_BUDGET",
        "scientific_scope": "channel-observation technical envelope only; no business or method value",
        "checks": checks,
        "scenario_ids": [branch["id"] for branch in branches],
        "srs_aging_rows": rows,
        "primary_example": next(row for row in rows if row["speed_kmh"] == radio["mobility_kmh"]["primary"] and row["srs_period_slots"] == srs["primary_period_slots"]),
        "unresolved_before_business_E1": config["unresolved_before_business_E1"],
        "execution": config["execution_limits"],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_inf_srs_contract_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("r20_6g_tsn/artifacts/jf_r20_channel_aware_inf_srs_preflight_v1/results.json"))
    args = parser.parse_args()
    result = run(args.config.resolve(), args.output.resolve())
    print(json.dumps({"decision": result["decision"], "primary_example": result["primary_example"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
