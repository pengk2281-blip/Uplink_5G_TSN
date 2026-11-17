from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Iterable, Iterator, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn" / "configs" / "jf_r20_rl_successor_e1a0_temporal_allocation_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn" / "artifacts" / "jf_r20_rl_successor_e1a0_preflight_v1" / "results.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weak_compositions(total: int, parts: int) -> Iterator[Tuple[int, ...]]:
    """Yield non-negative integer vectors of length parts summing to total."""
    for bars in itertools.combinations(range(total + parts - 1), parts - 1):
        previous = -1
        values = []
        for bar in (*bars, total + parts - 1):
            values.append(bar - previous - 1)
            previous = bar
        yield tuple(values)


def repeated_windows(config: dict, epochs: int) -> Tuple[Tuple[int, int, int], ...]:
    epoch_ticks = int(config["time_grid"]["epoch_ticks"])
    base_starts = (13168, 15360, 17568, 19760, 21952, 24144, 26336, 28528)
    duration = 2192
    return tuple(
        (epoch * epoch_ticks + start, epoch * epoch_ticks + start + duration, index)
        for epoch in range(epochs)
        for index, start in enumerate(base_starts)
    )


def response_equivalence_classes(config: dict, epochs: int = 7) -> Tuple[Tuple[int, int], ...]:
    coordinate = config["uncertainty"]["response_delay_ticks"]
    minimum = int(coordinate["minimum"])
    maximum = int(coordinate["maximum"])
    windows = repeated_windows(config, epochs)
    source_ends = [end for start, end, _ in windows if start < int(config["time_grid"]["epoch_ticks"])]
    future_starts = [start for start, _, _ in windows]
    points = {minimum, maximum + 1}
    for end in source_ends:
        for start in future_starts:
            difference = start - end
            if minimum <= difference <= maximum:
                points.add(difference)
                if difference + 1 <= maximum + 1:
                    points.add(difference + 1)
    ordered = sorted(points)
    return tuple(
        (left, right - 1)
        for left, right in zip(ordered, ordered[1:])
        if left <= right - 1
    )


def retry_sequence(
    template: Sequence[int], config: dict, delay: int, epochs: int = 7
) -> Tuple[int, ...]:
    windows = repeated_windows(config, epochs)
    active = [
        (start, end, ordinal)
        for ordinal, (start, end, index) in enumerate(windows)
        if template[index] > 0
    ]
    ready = 0
    attempts = []
    cursor = 0
    while cursor < len(active):
        while cursor < len(active) and active[cursor][0] < ready:
            cursor += 1
        if cursor >= len(active):
            break
        start, end, ordinal = active[cursor]
        attempts.append(ordinal)
        ready = end + delay
        cursor += 1
    return tuple(attempts)


def lane_profile(template: Sequence[int], n_rb: int, branch: str) -> Tuple[int, ...]:
    if branch == "frequency_disjoint_coexistence":
        return tuple((48 - q * n_rb) // 12 for q in template)
    if branch == "conservative_cb_exclusive":
        return tuple(0 if q else 4 for q in template)
    raise ValueError(branch)


def run(config_path: Path = DEFAULT_CONFIG) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    action = config["action"]
    templates = tuple(
        weak_compositions(
            int(action["fixed_total_cb_units"]),
            int(action["allocation_window_count"]),
        )
    )
    classes = response_equivalence_classes(config)

    enumeration_started = time.perf_counter()
    retry_signatures = set()
    action_response_pairs = 0
    for template in templates:
        for lower, _ in classes:
            retry_signatures.add(retry_sequence(template, config, lower))
            action_response_pairs += 1
    enumeration_seconds = time.perf_counter() - enumeration_started

    branches = tuple(config["resource"]["branches"])
    rb_options = tuple(int(value) for value in action["cb_prb_options"])
    lane_profiles = {
        f"{branch}_rb{n_rb}": len(
            {lane_profile(template, n_rb, branch) for template in templates}
        )
        for branch in branches
        for n_rb in rb_options
    }
    rb_profile_equivalence = all(
        lane_profile(template, 1, branch) == lane_profile(template, 2, branch)
        for branch in branches
        for template in templates
    )

    traffic_family_count = 2 + len(config["traffic"]["pressure_sensitivity"])
    naive_registered_units = (
        len(templates)
        * len(classes)
        * len(branches)
        * len(rb_options)
        * len(config["uncertainty"]["p_det_grid"])
        * len(config["traffic"]["event_deadline_ms"])
        * traffic_family_count
    )
    pair_rate = action_response_pairs / max(enumeration_seconds, 1e-12)

    expected_template_count = int(action["template_count"])
    checks = {
        "template_count_matches_contract": len(templates) == expected_template_count,
        "all_templates_sum_to_fixed_total": all(sum(template) == 4 for template in templates),
        "response_classes_cover_full_integer_range": (
            classes[0][0] == config["uncertainty"]["response_delay_ticks"]["minimum"]
            and classes[-1][1] == config["uncertainty"]["response_delay_ticks"]["maximum"]
            and all(left_next == right + 1 for (_, right), (left_next, _) in zip(classes, classes[1:]))
        ),
        "lane_caps_are_physical": all(
            all(0 <= lane <= 4 for lane in lane_profile(template, n_rb, branch))
            for template in templates
            for n_rb in rb_options
            for branch in branches
        ),
        "no_training_or_confirmation": (
            config["budget"]["training_updates"] == 0
            and config["budget"]["evaluation_or_confirmation_accesses"] == 0
        ),
    }
    if not all(checks.values()):
        decision = "INVALID_STRUCTURAL_PREFLIGHT"
    else:
        decision = "PASS_ACTION_RESPONSE_ENUMERATION__REQUIRE_EXACT_TRANSITION_COST_PREFLIGHT"

    return {
        "protocol_id": config["id"],
        "decision": decision,
        "scope": {
            "business_objectives_evaluated": 0,
            "traffic_samples": 0,
            "controllers_evaluated": 0,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
        "summary": {
            "template_count": len(templates),
            "response_equivalence_class_count": len(classes),
            "action_response_pair_count": action_response_pairs,
            "unique_retry_sequence_count": len(retry_signatures),
            "lane_profile_count_by_branch_and_rb": lane_profiles,
            "rb_options_are_lane_profile_equivalent_at_q_total_4": rb_profile_equivalence,
            "naive_registered_action_cell_units_before_population_and_endpoint_state": naive_registered_units,
            "structural_pair_enumeration_seconds": enumeration_seconds,
            "structural_pairs_per_second": pair_rate,
            "formal_runtime_estimate_seconds": None,
            "formal_runtime_estimate_blocker": "exact hidden-population retry transition and complete ACK-CQF endpoint evaluator not implemented or costed",
        },
        "checks": checks,
        "response_classes": [
            {"minimum_ticks": lower, "maximum_ticks": upper}
            for lower, upper in classes
        ],
        "representative_templates": {
            "all_early": list(templates[-1]),
            "spread_first_four": [1, 1, 1, 1, 0, 0, 0, 0],
            "all_late": list(templates[0]),
        },
        "provenance": {
            "config_path": str(config_path.relative_to(ROOT)),
            "config_sha256": sha256(config_path),
            "implementation_sha256": sha256(Path(__file__)),
        },
        "wall_clock_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

