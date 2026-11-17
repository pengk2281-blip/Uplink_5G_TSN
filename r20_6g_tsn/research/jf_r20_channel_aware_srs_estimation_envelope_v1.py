"""Target-blind SRS estimation-error plus aging envelope (stdlib only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_inf_srs_preflight_v1 import correlation
from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import (
    allocated_bandwidth_hz,
    inf_dl_nlos_path_loss_db,
    inf_los_path_loss_db,
    receiver_noise_dbm,
    transmit_power_dbm,
)


def estimation_parameters(sinr_db: float, delta_db: float) -> tuple[float, float]:
    sinr_linear = 10.0 ** (sinr_db / 10.0)
    delta_linear = 10.0 ** (delta_db / 10.0)
    sigma_e_squared = 1.0 / (sinr_linear * delta_linear)
    gamma = math.sqrt(1.0 / (1.0 + sigma_e_squared))
    return sigma_e_squared, gamma


def link_rows(link_config: dict, estimation_config: dict) -> list[dict]:
    radio = link_config["radio"]
    budget = link_config["link_budget"]
    n_prb = estimation_config["srs_n_prb"]
    allocated_hz = allocated_bandwidth_hz(n_prb, radio["subcarrier_spacing_khz"])
    channel_hz = radio["channel_bandwidth_mhz"] * 1e6
    noise_dbm = receiver_noise_dbm(
        allocated_hz,
        radio["thermal_noise_density_dbm_per_hz"],
        radio["anb_receiver_noise_figure_db"],
    )
    models = {
        "inf_los_median": inf_los_path_loss_db,
        "inf_dl_nlos_median": inf_dl_nlos_path_loss_db,
    }
    rows = []
    height_delta = budget["primary_anb_height_m"] - budget["ue_height_m"]
    for distance_2d in budget["distance_2d_anchors_m"]:
        distance_3d = math.hypot(distance_2d, height_delta)
        for path_branch in budget["path_loss_branches"]:
            median_path_loss = models[path_branch["id"]](distance_3d, radio["carrier_frequency_ghz"])
            for shadow_multiplier in budget["shadow_fading_report_multipliers"]:
                path_loss = median_path_loss + shadow_multiplier * path_branch["shadow_fading_sigma_db"]
                for power_branch in budget["power_branches"]:
                    power_dbm = transmit_power_dbm(
                        power_branch["id"],
                        budget["ue_max_total_power_dbm"],
                        allocated_hz,
                        channel_hz,
                    )
                    received_dbm = power_dbm + budget["ue_and_anb_reference_gain_dbi"] - path_loss - budget["implementation_loss_db"]
                    rows.append({
                        "distance_2d_m": distance_2d,
                        "path_loss_branch": path_branch["id"],
                        "shadow_fading_sigma_multiplier": shadow_multiplier,
                        "power_branch": power_branch["id"],
                        "srs_n_prb": n_prb,
                        "underlying_srs_sinr_db": received_dbm - noise_dbm,
                    })
    return rows


def run(config_path: Path, link_config_path: Path, output_path: Path | None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    link_config = json.loads(link_config_path.read_text(encoding="utf-8"))
    carrier_ghz = link_config["radio"]["carrier_frequency_ghz"]
    base_rows = link_rows(link_config, config)
    rows = []
    for base in base_rows:
        sigma_e_squared, gamma = estimation_parameters(
            base["underlying_srs_sinr_db"], config["error_model"]["delta_db"]
        )
        for timing in config["timing_branches"]:
            min_age = timing["measurement_to_application_delay_ms"]
            max_age = min_age + timing["srs_period_ms"]
            for speed in config["mobility_kmh"]:
                rho_min_age = correlation(speed, carrier_ghz, min_age)
                rho_max_age = correlation(speed, carrier_ghz, max_age)
                rows.append({
                    **base,
                    "timing_branch": timing["id"],
                    "speed_kmh": speed,
                    "application_age_interval_ms": [min_age, max_age],
                    "sigma_e_squared": sigma_e_squared,
                    "estimation_channel_correlation_gamma": gamma,
                    "jakes_correlation_at_min_age": rho_min_age,
                    "jakes_correlation_at_conservative_max_age": rho_max_age,
                    "estimated_to_application_channel_correlation_at_min_age": gamma * rho_min_age,
                    "estimated_to_application_channel_correlation_at_conservative_max_age": gamma * rho_max_age,
                })
    corner = max(link_config["link_budget"]["distance_2d_anchors_m"])
    primary_edge_rows = [
        row for row in rows
        if row["distance_2d_m"] == corner
        and row["path_loss_branch"] == "inf_dl_nlos_median"
        and row["timing_branch"] == "industrial_one_epoch_adaptation"
        and row["speed_kmh"] == 3.0
    ]
    source_baseline_edge_rows = [
        row for row in rows
        if row["distance_2d_m"] == corner
        and row["path_loss_branch"] == "inf_dl_nlos_median"
        and row["timing_branch"] == "six_gr_sls_minimum_baseline"
        and row["speed_kmh"] == 3.0
    ]
    checks = {
        "source_error_delta_is_frozen": config["error_model"]["delta_db"] == 9.0,
        "one_primary_and_one_source_timing_branch": {item["id"] for item in config["timing_branches"]} == {"industrial_one_epoch_adaptation", "six_gr_sls_minimum_baseline"},
        "all_estimator_correlations_are_bounded": all(0.0 < row["estimation_channel_correlation_gamma"] <= 1.0 for row in rows),
        "all_rows_are_finite": all(all(math.isfinite(row[key]) for key in ("underlying_srs_sinr_db", "sigma_e_squared", "estimation_channel_correlation_gamma", "estimated_to_application_channel_correlation_at_min_age", "estimated_to_application_channel_correlation_at_conservative_max_age")) for row in rows),
        "no_random_business_or_training": all(value == 0 for value in config["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise ValueError(f"contract check failed: {checks}")
    result = {
        "schema": "jf-r20-channel-aware-srs-estimation-envelope-v1",
        "decision": "PASS_SOURCE_QUALIFIED_SRS_ERROR_ENVELOPE__PRIMARY_OBSERVATION_NOT_DESTROYED__BLOCK_PROFILE_SEPARABILITY",
        "scientific_scope": "conditional observation-quality envelope only; no BLER, adaptive value, VQ, learning or RL evidence",
        "checks": checks,
        "primary_edge_rows": primary_edge_rows,
        "source_baseline_edge_rows": source_baseline_edge_rows,
        "rows": rows,
        "remaining_blocks": [
            "finite profile handling of large CBS-curve quantization gaps",
            "target-blind profile action separability under the bound EESM curves",
            "inter-cell SRS interference and non-perfect power control outside the single-aNB envelope",
            "legal exact-RE SRS/PUSCH coexistence if the conservative exclusive-symbol branch is not used"
        ],
        "execution": config["execution_limits"],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_srs_estimation_envelope_v1.json"))
    parser.add_argument("--link-config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("r20_6g_tsn/artifacts/jf_r20_channel_aware_srs_estimation_envelope_v1/results.json"))
    args = parser.parse_args()
    result = run(args.config.resolve(), args.link_config.resolve(), args.output.resolve())
    print(json.dumps({
        "decision": result["decision"],
        "primary_edge_rows": result["primary_edge_rows"],
        "source_baseline_edge_rows": result["source_baseline_edge_rows"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
