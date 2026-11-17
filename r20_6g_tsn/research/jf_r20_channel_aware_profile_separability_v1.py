"""Target-blind CBS robustness and fixed-payload EESM separability preflight."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import time
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import (
    parse_eesm_cbs,
    run as compatibility_run,
)
from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import link_budget_rows


FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def parse_numbers(text: str) -> tuple[float, ...]:
    return tuple(float(value) for value in FLOAT_RE.findall(text))


def parse_eesm_curves(source: str) -> dict[int, dict[int, dict[int, tuple[tuple[float, ...], tuple[float, ...]]]]]:
    bg2_marker = re.search(r"\{\s*// BG TYPE 2", source)
    beta_marker = source.find("static const std::vector<double> BetaTable1")
    bg1_start = source.find("// BG TYPE 1")
    if not bg2_marker or beta_marker < 0 or bg1_start < 0:
        raise ValueError("cannot locate EESM Table 1 sections")
    sections = {1: source[bg1_start:bg2_marker.start()], 2: source[bg2_marker.start():beta_marker]}
    result: dict[int, dict[int, dict[int, tuple[tuple[float, ...], tuple[float, ...]]]]] = {}
    tuple_pattern = re.compile(
        r"DoubleTuple\s*\{\s*\{([^{}]*)\}\s*,(?:\s*//[^\r\n]*)?\s*\{([^{}]*)\}",
        re.MULTILINE,
    )
    for graph, section in sections.items():
        markers = list(re.finditer(r"//\s*MCS\s+(\d+)", section))
        per_mcs: dict[int, dict[int, tuple[tuple[float, ...], tuple[float, ...]]]] = {}
        for index, marker in enumerate(markers):
            mcs = int(marker.group(1))
            end = markers[index + 1].start() if index + 1 < len(markers) else len(section)
            body = section[marker.end():end]
            key_markers = list(re.finditer(r"\{\s*(\d+)U\s*,", body))
            curves: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}
            for key_index, key_marker in enumerate(key_markers):
                key = int(key_marker.group(1))
                key_end = key_markers[key_index + 1].start() if key_index + 1 < len(key_markers) else len(body)
                match = tuple_pattern.search(body[key_marker.end():key_end])
                if key == 0:
                    continue
                if match is None:
                    raise ValueError(f"missing curve tuple BG{graph} MCS{mcs} CBS{key}")
                sinr = parse_numbers(match.group(1))
                bler = parse_numbers(match.group(2))
                if not sinr or len(sinr) != len(bler) or tuple(sorted(sinr)) != sinr:
                    raise ValueError(f"invalid curve BG{graph} MCS{mcs} CBS{key}")
                if any(value < 0.0 or value > 1.0 for value in bler):
                    raise ValueError(f"invalid BLER BG{graph} MCS{mcs} CBS{key}")
                curves[key] = (sinr, bler)
            per_mcs[mcs] = curves
        result[graph] = per_mcs
    return result


def cbs_bracket(keys: list[int], computed: int) -> tuple[int, int | None]:
    if not keys:
        raise ValueError("empty CBS key set")
    position = bisect.bisect_right(keys, computed)
    lower = keys[position - 1] if position > 0 else keys[0]
    upper_position = bisect.bisect_left(keys, computed)
    upper = keys[upper_position] if upper_position < len(keys) else None
    return lower, upper


def step_bler(curve: tuple[tuple[float, ...], tuple[float, ...]], sinr_db: float) -> float:
    sinr, bler = curve
    if sinr_db < sinr[0]:
        return 1.0
    if sinr_db > sinr[-1]:
        return 0.0
    index = bisect.bisect_right(sinr, sinr_db) - 1
    return bler[index]


def tb_success(curve: tuple[tuple[float, ...], tuple[float, ...]], sinr_db: float, blocks: int) -> float:
    cbler = step_bler(curve, sinr_db)
    return (1.0 - cbler) ** blocks


def exact_partition(curves: list[tuple[tuple[float, ...], tuple[float, ...]]]) -> list[float]:
    knots = sorted({value for curve in curves for value in curve[0]})
    if not knots:
        raise ValueError("no SINR knots")
    points = [knots[0] - 1.0]
    for index, knot in enumerate(knots):
        points.append(knot)
        if index + 1 < len(knots):
            points.append((knot + knots[index + 1]) / 2.0)
    points.append(knots[-1] + 1.0)
    return points


def support_segments(values: list[float], partition: list[float]) -> list[list[float]]:
    """Collapse adjacent exact-partition witnesses without claiming interpolation."""
    if not values:
        return []
    index_by_point = {point: index for index, point in enumerate(partition)}
    indices = sorted(index_by_point[value] for value in values)
    segments = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            segments.append([partition[start], partition[previous]])
            start = index
        previous = index
    segments.append([partition[start], partition[previous]])
    return segments


def dominates(a: dict, b: dict, points: list[float], curves: dict, tolerance: float = 1e-15) -> bool:
    if (a["n_prb"], a["n_symbols"]) != (b["n_prb"], b["n_symbols"]):
        return False
    strict = False
    for point in points:
        for variant in ("lower_cbs", "upper_cbs"):
            a_success = tb_success(curves[a["base_graph"]][a["mcs"]][a[variant]], point, a["code_blocks"])
            b_success = tb_success(curves[b["base_graph"]][b["mcs"]][b[variant]], point, b["code_blocks"])
            if a_success + tolerance < b_success:
                return False
            strict = strict or a_success > b_success + tolerance
    return strict


def run(
    config_path: Path,
    compatibility_config_path: Path,
    link_config_path: Path,
    output_path: Path | None,
) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    link_config = json.loads(link_config_path.read_text(encoding="utf-8"))
    compatibility = compatibility_run(compatibility_config_path, None)
    root = compatibility_config_path.parents[2]
    source_path = root / "tmp/cttc_lena_nr_v5_1/model/nr-eesm-t1.cc"
    source = source_path.read_text(encoding="utf-8")
    curves = parse_eesm_curves(source)
    parsed_keys = parse_eesm_cbs(source)
    curve_keys = {
        graph: {mcs: tuple(sorted(per_mcs)) for mcs, per_mcs in graph_curves.items()}
        for graph, graph_curves in curves.items()
    }
    keys_match = curve_keys == parsed_keys
    technical = [profile.copy() for profile in compatibility["profiles"] if profile["technical_profile"]]
    for profile in technical:
        keys = list(curve_keys[profile["base_graph"]][profile["mcs"]])
        lower, upper = cbs_bracket(keys, profile["computed_cbs_bits"])
        profile["lower_cbs"] = lower
        profile["upper_cbs"] = upper
        profile["lower_gap_bits"] = profile["computed_cbs_bits"] - lower
        profile["upper_gap_bits"] = None if upper is None else upper - profile["computed_cbs_bits"]
        profile["two_sided_cbs"] = upper is not None
    robust = [profile for profile in technical if profile["two_sided_cbs"]]
    relevant_curves = []
    for profile in robust:
        relevant_curves.append(curves[profile["base_graph"]][profile["mcs"]][profile["lower_cbs"]])
        relevant_curves.append(curves[profile["base_graph"]][profile["mcs"]][profile["upper_cbs"]])
    points = exact_partition(relevant_curves)

    dominated_by: dict[str, list[str]] = {profile["profile_id"]: [] for profile in robust}
    for candidate in robust:
        for challenger in robust:
            if candidate is not challenger and dominates(challenger, candidate, points, curves):
                dominated_by[candidate["profile_id"]].append(challenger["profile_id"])
    undominated = [profile for profile in robust if not dominated_by[profile["profile_id"]]]
    undominated_by_shape: dict[str, list[str]] = {}
    for profile in undominated:
        key = f"{profile['n_prb']}x{profile['n_symbols']}"
        undominated_by_shape.setdefault(key, []).append(profile["profile_id"])

    robust_winner_points: dict[str, list[float]] = {profile["profile_id"]: [] for profile in robust}
    lower_winner_ids: set[str] = set()
    upper_winner_ids: set[str] = set()
    transition_points = []
    pair_crossings = []
    for point in points:
        interval = {}
        for profile in robust:
            lower_success = tb_success(curves[profile["base_graph"]][profile["mcs"]][profile["lower_cbs"]], point, profile["code_blocks"])
            upper_success = tb_success(curves[profile["base_graph"]][profile["mcs"]][profile["upper_cbs"]], point, profile["code_blocks"])
            interval[profile["profile_id"]] = (min(lower_success, upper_success), max(lower_success, upper_success))
        is_transition = any(
            0.0 < value < 1.0
            for values in interval.values()
            for value in values
        )
        if is_transition:
            transition_points.append(point)
            lower_best = max(item[0] for item in interval.values())
            upper_best = max(item[1] for item in interval.values())
            lower_winner_ids.update(profile_id for profile_id, values in interval.items() if abs(values[0] - lower_best) <= 1e-15)
            upper_winner_ids.update(profile_id for profile_id, values in interval.items() if abs(values[1] - upper_best) <= 1e-15)
        for profile_id, values in interval.items():
            other_upper = max((other[1] for other_id, other in interval.items() if other_id != profile_id), default=-math.inf)
            if values[0] > other_upper + 1e-15:
                robust_winner_points[profile_id].append(point)

    for index, a in enumerate(robust):
        for b in robust[index + 1:]:
            a_definitely_better = False
            b_definitely_better = False
            for point in points:
                a_values = [tb_success(curves[a["base_graph"]][a["mcs"]][a[key]], point, a["code_blocks"]) for key in ("lower_cbs", "upper_cbs")]
                b_values = [tb_success(curves[b["base_graph"]][b["mcs"]][b[key]], point, b["code_blocks"]) for key in ("lower_cbs", "upper_cbs")]
                a_definitely_better |= min(a_values) > max(b_values) + 1e-15
                b_definitely_better |= min(b_values) > max(a_values) + 1e-15
            if a_definitely_better and b_definitely_better:
                pair_crossings.append([a["profile_id"], b["profile_id"]])

    robust_unique_winners = {profile_id: values for profile_id, values in robust_winner_points.items() if values}
    profile_by_id = {profile["profile_id"]: profile for profile in robust}
    link_rows = link_budget_rows(link_config)
    flat_snr_envelope_by_prb = {
        str(n_prb): [
            min(row["noise_limited_snr_db"] for row in link_rows if row["n_prb"] == n_prb),
            max(row["noise_limited_snr_db"] for row in link_rows if row["n_prb"] == n_prb),
        ]
        for n_prb in sorted({row["n_prb"] for row in link_rows})
    }
    reachable_robust_unique_winner_points = {
        profile_id: [
            point for point in values
            if flat_snr_envelope_by_prb[str(profile_by_id[profile_id]["n_prb"])][0]
            <= point
            <= flat_snr_envelope_by_prb[str(profile_by_id[profile_id]["n_prb"])][1]
        ]
        for profile_id, values in robust_unique_winners.items()
    }
    reachable_robust_unique_winner_points = {
        profile_id: values
        for profile_id, values in reachable_robust_unique_winner_points.items()
        if values
    }
    checks = {
        "curve_keys_match_compatibility_parser": keys_match,
        "fixed_payload_and_no_aggregation": config["fixed_payload"]["payload_bits"] == 256 and config["fixed_payload"]["pdus_per_tb"] == 1 and not config["fixed_payload"]["aggregation_or_fragment_coalescing"],
        "fixed_equal_resource_area": all(profile["gross_prb_symbols"] == config["resource_rule"]["gross_prb_symbols_per_tb"] for profile in technical),
        "nonempty_two_sided_robust_set": bool(robust),
        "exact_step_partition_nonempty": bool(points),
        "no_business_or_training": all(value == 0 for value in config["execution_limits"].values()),
        "link_budget_profile_prbs_cover_winners": all(
            str(profile_by_id[profile_id]["n_prb"]) in flat_snr_envelope_by_prb
            for profile_id in robust_unique_winners
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"preflight check failed: {checks}")

    multiple_robust_reliability_winners = len(reachable_robust_unique_winner_points) >= 2
    decision = (
        "PASS_ROBUST_PROFILE_RELIABILITY_SEPARABILITY__BUSINESS_E1_STILL_CLOSED"
        if multiple_robust_reliability_winners
        else "STOP_CHANNEL_ADAPTIVE_CAPACITY_CLAIM__FIXED_PAYLOAD_EQUAL_RESOURCE_HAS_NO_ROBUST_MULTI_PROFILE_WINNER"
    )
    result = {
        "schema": "jf-r20-channel-aware-profile-separability-v1",
        "decision": decision,
        "scientific_scope": "perfect-current-SINR fixed-payload EESM upper-bound only; geometry and business endpoints are not scalarized",
        "checks": checks,
        "counts": {
            "technical_profiles": len(technical),
            "two_sided_cbs_profiles": len(robust),
            "excluded_without_upper_curve": len(technical) - len(robust),
            "exact_partition_points": len(points),
            "nontrivial_transition_points": len(transition_points),
            "same_geometry_robustly_undominated_profiles": len(undominated),
            "robust_unique_reliability_winner_profiles": len(robust_unique_winners),
            "link_envelope_reachable_robust_unique_winner_profiles": len(reachable_robust_unique_winner_points),
            "two_sided_robust_pair_crossings": len(pair_crossings),
        },
        "same_geometry_undominated_by_shape": {key: sorted(values) for key, values in sorted(undominated_by_shape.items())},
        "robust_unique_winner_support_envelopes": {
            profile_id: [min(values), max(values)] for profile_id, values in sorted(robust_unique_winners.items())
        },
        "robust_unique_winner_support_segments": {
            profile_id: support_segments(values, points)
            for profile_id, values in sorted(robust_unique_winners.items())
        },
        "robust_unique_winner_point_counts": {
            profile_id: len(values) for profile_id, values in sorted(robust_unique_winners.items())
        },
        "robust_unique_winner_points": {
            profile_id: values for profile_id, values in sorted(robust_unique_winners.items())
        },
        "registered_flat_snr_envelope_by_prb_db": flat_snr_envelope_by_prb,
        "reachable_robust_unique_winner_support_envelopes": {
            profile_id: [min(values), max(values)]
            for profile_id, values in sorted(reachable_robust_unique_winner_points.items())
        },
        "reachable_robust_unique_winner_support_segments": {
            profile_id: support_segments(values, points)
            for profile_id, values in sorted(reachable_robust_unique_winner_points.items())
        },
        "lower_bound_winner_ids_over_partition": sorted(lower_winner_ids),
        "upper_bound_winner_ids_over_partition": sorted(upper_winner_ids),
        "robust_pair_crossings": pair_crossings,
        "profiles": technical,
        "dominance": dominated_by,
        "interpretation_limits": [
            "TBS surplus is not application capacity because the frozen contract carries one 256-bit PDU per TB",
            "2/4/6-symbol shapes retain unsolved latency and concurrent packing tradeoffs; this probe cannot close them",
            "perfect-current-SINR is an information upper bound and does not establish deployable profile selection",
            "the link-budget reachability check is a flat noise-limited envelope, not a probability or fading calibration",
            "a curve-table crossing is not adaptive, VQ, learning or RL value"
        ],
        "execution": config["execution_limits"],
        "runtime_seconds": time.perf_counter() - started,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_profile_separability_v1.json"))
    parser.add_argument("--compatibility-config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json"))
    parser.add_argument("--link-config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"))
    args = parser.parse_args()
    result = run(
        args.config.resolve(),
        args.compatibility_config.resolve(),
        args.link_config.resolve(),
        args.output.resolve(),
    )
    print(json.dumps({
        "decision": result["decision"],
        "counts": result["counts"],
        "same_geometry_undominated_by_shape": result["same_geometry_undominated_by_shape"],
        "robust_unique_winner_support_segments": result["robust_unique_winner_support_segments"],
        "reachable_robust_unique_winner_support_segments": result["reachable_robust_unique_winner_support_segments"],
        "runtime_seconds": result["runtime_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
