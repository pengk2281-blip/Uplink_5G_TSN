"""Target-blind UL link-budget and SRS resource-ledger envelope (stdlib only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def inf_los_path_loss_db(distance_3d_m: float, carrier_ghz: float) -> float:
    if distance_3d_m < 1.0:
        raise ValueError("InF path-loss distance must be at least 1 m")
    return 31.84 + 21.5 * math.log10(distance_3d_m) + 19.0 * math.log10(carrier_ghz)


def inf_dl_nlos_path_loss_db(distance_3d_m: float, carrier_ghz: float) -> float:
    los = inf_los_path_loss_db(distance_3d_m, carrier_ghz)
    nlos_prime = 18.6 + 35.7 * math.log10(distance_3d_m) + 20.0 * math.log10(carrier_ghz)
    return max(los, nlos_prime)


def allocated_bandwidth_hz(n_prb: int, subcarrier_spacing_khz: float) -> float:
    return n_prb * 12.0 * subcarrier_spacing_khz * 1000.0


def receiver_noise_dbm(bandwidth_hz: float, noise_density_dbm_hz: float, noise_figure_db: float) -> float:
    return noise_density_dbm_hz + 10.0 * math.log10(bandwidth_hz) + noise_figure_db


def transmit_power_dbm(branch_id: str, maximum_dbm: float, allocated_hz: float, channel_hz: float) -> float:
    if branch_id == "total_power_limited_upper_envelope":
        return maximum_dbm
    if branch_id == "fixed_20mhz_psd_reference":
        return maximum_dbm + 10.0 * math.log10(allocated_hz / channel_hz)
    raise ValueError(f"unknown power branch: {branch_id}")


def srs_overhead_rows(config: dict) -> list[dict]:
    ledger = config["srs_ledger"]
    radio = config["radio"]
    rows = []
    for comb in ledger["comb_values"]:
        occupied_re = ledger["sounding_prbs"] * 12.0 / comb * ledger["symbols_per_occasion"]
        exact_prb_symbols_per_occasion = occupied_re / 12.0
        exclusive_prb_symbols_per_occasion = ledger["sounding_prbs"] * ledger["symbols_per_occasion"]
        for period_ms in ledger["period_ms"]:
            occasions_per_epoch = radio["epoch_ms"] / period_ms
            exact = exact_prb_symbols_per_occasion * occasions_per_epoch
            exclusive = exclusive_prb_symbols_per_occasion * occasions_per_epoch
            rows.append({
                "comb": comb,
                "period_ms": period_ms,
                "occasions_per_epoch": occasions_per_epoch,
                "exact_re_equivalent_prb_symbols_per_epoch": exact,
                "exclusive_symbol_prb_symbols_per_epoch": exclusive,
                "exact_re_fraction_of_gross": exact / radio["gross_ul_prb_symbols"],
                "exclusive_symbol_fraction_of_gross": exclusive / radio["gross_ul_prb_symbols"],
            })
    return rows


def conservative_primary_packing(config: dict) -> dict:
    """Exact count for one full-band blocked symbol and even-duration profiles.

    Every registered profile has an even time length.  In each free run, every
    frequency column can therefore cover at most the largest even number of
    symbols.  The 12x2 profile attains that bound, so this is not a heuristic.
    """
    ledger = config["srs_ledger"]
    u_symbols = ledger["u_data_symbols_per_epoch"]
    baseline = ledger["baseline_two_symbol_lanes_per_epoch"]
    if ledger["primary_period_ms"] != config["radio"]["epoch_ms"]:
        raise ValueError("primary exact packing currently requires one SRS occasion per epoch")
    if any(length % 2 for length in ledger["profile_time_lengths_symbols"]):
        raise ValueError("even-duration packing proof does not apply")
    rows = []
    for blocked_symbol in range(u_symbols):
        free_runs = [blocked_symbol, u_symbols - blocked_symbol - 1]
        max_profiles = 4 * sum(run // 2 for run in free_runs)
        rows.append({
            "blocked_u_symbol_index": blocked_symbol,
            "free_run_lengths_symbols": free_runs,
            "max_24_prb_symbol_profiles": max_profiles,
        })
    counts = {row["max_24_prb_symbol_profiles"] for row in rows}
    return {
        "proof": "all registered profile durations are even; each free run loses one symbol iff odd, and 12x2 rectangles attain the bound",
        "placement_rows": rows,
        "placement_invariant": len(counts) == 1,
        "baseline_profiles_without_srs": baseline,
        "profiles_with_one_exclusive_srs_symbol": min(counts),
        "lost_profiles": baseline - min(counts),
        "effective_lost_prb_symbols": 24 * (baseline - min(counts)),
    }


def link_budget_rows(config: dict) -> list[dict]:
    radio = config["radio"]
    budget = config["link_budget"]
    channel_hz = radio["channel_bandwidth_mhz"] * 1e6
    height_delta = budget["primary_anb_height_m"] - budget["ue_height_m"]
    path_loss_models = {
        "inf_los_median": inf_los_path_loss_db,
        "inf_dl_nlos_median": inf_dl_nlos_path_loss_db,
    }
    rows = []
    for distance_2d in budget["distance_2d_anchors_m"]:
        distance_3d = math.hypot(distance_2d, height_delta)
        for path_branch in budget["path_loss_branches"]:
            path_loss = path_loss_models[path_branch["id"]](distance_3d, radio["carrier_frequency_ghz"])
            for shadow_multiplier in budget["shadow_fading_report_multipliers"]:
                charged_path_loss = path_loss + shadow_multiplier * path_branch["shadow_fading_sigma_db"]
                for n_prb in budget["profile_prbs"]:
                    allocated_hz = allocated_bandwidth_hz(n_prb, radio["subcarrier_spacing_khz"])
                    noise_dbm = receiver_noise_dbm(
                        allocated_hz,
                        radio["thermal_noise_density_dbm_per_hz"],
                        radio["anb_receiver_noise_figure_db"],
                    )
                    for power_branch in budget["power_branches"]:
                        power_dbm = transmit_power_dbm(
                            power_branch["id"],
                            budget["ue_max_total_power_dbm"],
                            allocated_hz,
                            channel_hz,
                        )
                        received_dbm = (
                            power_dbm
                            + budget["ue_and_anb_reference_gain_dbi"]
                            - charged_path_loss
                            - budget["implementation_loss_db"]
                        )
                        rows.append({
                            "distance_2d_m": distance_2d,
                            "distance_3d_m": distance_3d,
                            "path_loss_branch": path_branch["id"],
                            "shadow_fading_sigma_multiplier": shadow_multiplier,
                            "charged_path_loss_db": charged_path_loss,
                            "n_prb": n_prb,
                            "allocated_bandwidth_hz": allocated_hz,
                            "power_branch": power_branch["id"],
                            "transmit_power_dbm": power_dbm,
                            "receiver_noise_dbm": noise_dbm,
                            "received_power_dbm": received_dbm,
                            "noise_limited_snr_db": received_dbm - noise_dbm,
                        })
    return rows


def run(config_path: Path, output_path: Path | None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    radio = config["radio"]
    link_rows = link_budget_rows(config)
    srs_rows = srs_overhead_rows(config)
    primary_packing = conservative_primary_packing(config)
    budget = config["link_budget"]
    srs = config["srs_ledger"]
    primary_srs = next(
        row for row in srs_rows
        if row["comb"] == srs["primary_comb"] and row["period_ms"] == srs["primary_period_ms"]
    )
    corner_distance = max(budget["distance_2d_anchors_m"])
    corner_reference = [
        row for row in link_rows
        if row["distance_2d_m"] == corner_distance
        and row["path_loss_branch"] == "inf_dl_nlos_median"
        and row["shadow_fading_sigma_multiplier"] == 2.0
    ]
    checks = {
        "gross_ledger_identity": radio["controlled_prbs"] * radio["ul_symbols_per_epoch"] == radio["gross_ul_prb_symbols"],
        "profile_prbs_are_within_controlled_band": all(n <= radio["controlled_prbs"] for n in budget["profile_prbs"]),
        "registered_srs_combs": set(srs["comb_values"]) == {2, 4, 8},
        "positive_nonfree_primary_srs_cost": primary_srs["exact_re_equivalent_prb_symbols_per_epoch"] > 0,
        "srs_bounds_ordered": all(0 < row["exact_re_equivalent_prb_symbols_per_epoch"] <= row["exclusive_symbol_prb_symbols_per_epoch"] <= radio["gross_ul_prb_symbols"] for row in srs_rows),
        "primary_exclusive_packing_is_position_invariant": primary_packing["placement_invariant"],
        "finite_link_budget": all(math.isfinite(row["noise_limited_snr_db"]) for row in link_rows),
        "power_ceiling_respected": all(row["transmit_power_dbm"] <= budget["ue_max_total_power_dbm"] + 1e-12 for row in link_rows),
        "no_business_or_training": all(value == 0 for value in config["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise ValueError(f"contract check failed: {checks}")
    result = {
        "schema": "jf-r20-channel-aware-link-srs-ledger-v1",
        "decision": "PASS_CONDITIONAL_LINK_BUDGET_AND_CONSERVATIVE_SRS_PACKING__BLOCK_REALISTIC_ESTIMATION_AND_PROFILE_ROBUSTNESS",
        "scientific_scope": "noise-limited single-aNB physical envelope and SRS accounting only; no BLER or method value",
        "checks": checks,
        "primary_srs": primary_srs,
        "conservative_primary_packing": primary_packing,
        "corner_nlos_plus_2sigma_reference": corner_reference,
        "srs_rows": srs_rows,
        "link_budget_rows": link_rows,
        "remaining_blocks": [
            "exact-RE SRS/PUSCH coexistence and rate-matched TBS recalculation; the conservative exclusive-symbol branch is closed",
            "realistic SRS estimation error or auditable receiver implementation",
            "interference sensitivity beyond the registered single-aNB noise-limited slice",
            "CBS-curve quantization robustness for the finite profile set"
        ],
        "execution": config["execution_limits"],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("r20_6g_tsn/artifacts/jf_r20_channel_aware_link_srs_ledger_v1/results.json"))
    args = parser.parse_args()
    result = run(args.config.resolve(), args.output.resolve())
    print(json.dumps({
        "decision": result["decision"],
        "primary_srs": result["primary_srs"],
        "conservative_primary_packing": result["conservative_primary_packing"],
        "corner_nlos_plus_2sigma_reference": result["corner_nlos_plus_2sigma_reference"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
