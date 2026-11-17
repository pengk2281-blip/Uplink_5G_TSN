"""Target-blind profile-action geometry and selector-cost preflight.

No channel sample, BLER draw, traffic tape, deadline endpoint, controller
comparison, optimizer or learning update is executed here.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import (
    run as separability_run,
)
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_SEPARABILITY = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_separability_v1.json"
DEFAULT_COMPATIBILITY = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_e1_cost_preflight_v1/results.json"


@dataclass(frozen=True)
class Request:
    pool: str
    deadline_rank: int
    ordinal: int


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def action_vectors(protocol: Mapping) -> tuple[tuple[str, ...], ...]:
    profiles = tuple(item["id"] for item in protocol["profile_action"]["profiles"])
    pools = tuple(protocol["profile_action"]["service_pools"])
    return tuple(itertools.product(profiles, repeat=len(pools)))


def pack_requests(
    requests: Sequence[Request],
    action: Sequence[str],
    protocol: Mapping,
) -> tuple[dict, ...]:
    pools = tuple(protocol["profile_action"]["service_pools"])
    if len(action) != len(pools):
        raise ValueError("one profile is required for each service pool")
    profile_by_id = {item["id"]: item for item in protocol["profile_action"]["profiles"]}
    selected = dict(zip(pools, action))
    rows = len(protocol["resource_and_time_geometry"]["pair_end_ticks"])
    width = int(protocol["resource_and_time_geometry"]["controlled_prbs"])
    occupied = [0] * rows
    placements = []
    unplaceable_pools: set[str] = set()
    masks_by_width = {
        int(profile["n_prb"]): tuple(
            ((1 << int(profile["n_prb"])) - 1) << start
            for start in range(width - int(profile["n_prb"]) + 1)
        )
        for profile in profile_by_id.values()
    }
    ordered = sorted(requests, key=lambda item: (item.deadline_rank, pools.index(item.pool), item.ordinal))
    for request in ordered:
        if request.pool in unplaceable_pools:
            continue
        profile_id = selected[request.pool]
        profile = profile_by_id[profile_id]
        rectangle_width = int(profile["n_prb"])
        rectangle_height = int(profile["n_symbols"]) // 2
        placed = None
        for pair_start in range(rows - rectangle_height + 1):
            blocked = 0
            for pair in range(pair_start, pair_start + rectangle_height):
                blocked |= occupied[pair]
            for rb_start, mask in enumerate(masks_by_width[rectangle_width]):
                if not blocked & mask:
                    for pair in range(pair_start, pair_start + rectangle_height):
                        occupied[pair] |= mask
                    placed = {
                        "pool": request.pool,
                        "ordinal": request.ordinal,
                        "profile_id": profile_id,
                        "pair_start": pair_start,
                        "pair_end_exclusive": pair_start + rectangle_height,
                        "rb_start": rb_start,
                        "rb_end_exclusive": rb_start + rectangle_width,
                    }
                    placements.append(placed)
                    break
            if placed is not None:
                break
        if placed is None:
            # Occupancy only grows and every later request in this pool uses
            # the same rectangle, so later same-pool scans cannot succeed.
            unplaceable_pools.add(request.pool)
    return tuple(placements)


def validate_no_overlap(placements: Sequence[Mapping], protocol: Mapping) -> bool:
    rows = len(protocol["resource_and_time_geometry"]["pair_end_ticks"])
    width = int(protocol["resource_and_time_geometry"]["controlled_prbs"])
    grid = [[False] * width for _ in range(rows)]
    for item in placements:
        for pair in range(item["pair_start"], item["pair_end_exclusive"]):
            for rb in range(item["rb_start"], item["rb_end_exclusive"]):
                if grid[pair][rb]:
                    return False
                grid[pair][rb] = True
    return True


def technical_fixture(protocol: Mapping) -> tuple[Request, ...]:
    count = int(protocol["cost_and_execution"]["technical_fixture_requests_per_pool"])
    pools = protocol["profile_action"]["service_pools"]
    return tuple(
        Request(pool, 1 + ordinal % 6, ordinal)
        for pool in pools
        for ordinal in range(count)
    )


def first_start_endpoint(profile: Mapping, protocol: Mapping) -> dict:
    duration_pairs = int(profile["n_symbols"]) // 2
    tx_end = int(protocol["resource_and_time_geometry"]["pair_end_ticks"][duration_pairs - 1])
    adapter = K.build_adapter(K.load_contract())
    processing = adapter["time_adapter"]["retained_m0_processing_ticks"]
    entry = tx_end + int(processing["decode"]) + int(processing["radio_to_gateway_forward"])
    cycle = int(protocol["resource_and_time_geometry"]["cqf_cycle_ticks"])
    phase = int(protocol["resource_and_time_geometry"]["cqf_phase_tick"])
    delivery = K.BASE.strict_next_boundary(entry, phase, cycle) + cycle
    return {"tx_end_tick": tx_end, "gateway_entry_tick": entry, "one_hop_cqf_delivery_tick": delivery}


def run(
    protocol_path: Path = DEFAULT_PROTOCOL,
    separability_path: Path = DEFAULT_SEPARABILITY,
    compatibility_path: Path = DEFAULT_COMPATIBILITY,
    link_path: Path = DEFAULT_LINK,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict:
    started = time.perf_counter()
    protocol = load(protocol_path)
    separability = separability_run(separability_path, compatibility_path, link_path, None)
    profiles = protocol["profile_action"]["profiles"]
    selected_ids = {item["id"] for item in profiles}
    expected_ids = {
        profile_id
        for values in separability["same_geometry_undominated_by_shape"].values()
        for profile_id in values
    }
    actions = action_vectors(protocol)
    requests = technical_fixture(protocol)

    homogeneous_capacity = {}
    for profile in profiles:
        pool_count = len(protocol["profile_action"]["service_pools"])
        action = tuple(profile["id"] for _ in range(pool_count))
        placements = pack_requests(requests, action, protocol)
        homogeneous_capacity[profile["id"]] = len(placements)

    placement_rows = []
    for action in actions:
        placements = pack_requests(requests, action, protocol)
        placement_rows.append({
            "action": list(action),
            "placed": len(placements),
            "no_overlap": validate_no_overlap(placements, protocol),
            "used_prb_symbols": 24 * len(placements),
        })

    iterations = int(protocol["cost_and_execution"]["benchmark_iterations"])
    t0 = time.perf_counter()
    for _ in range(iterations):
        for action in actions:
            pack_requests(requests, action, protocol)
    one_step_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(iterations):
        for first in actions:
            pack_requests(requests, first, protocol)
            for second in actions:
                pack_requests(requests, second, protocol)
    two_step_seconds = time.perf_counter() - t0

    replay_epochs = 1005
    safety = 2.0
    one_step_per_epoch = one_step_seconds / iterations
    two_step_per_epoch = two_step_seconds / iterations
    projections = {
        "full_9_action_one_step_seconds_per_1005_epoch_replay_with_2x_safety": one_step_per_epoch * replay_epochs * safety,
        "full_9_by_9_two_step_seconds_per_1005_epoch_replay_with_2x_safety": two_step_per_epoch * replay_epochs * safety,
        "qualification": "profile packing and selector geometry only; channel, EESM draws, message state, ACK and CQF are excluded"
    }
    cap = float(protocol["cost_and_execution"]["profile_decision_component_cap_seconds_per_1005_epoch_replay"])
    checks = {
        "separability_parent_passed": separability["decision"].startswith("PASS_"),
        "selected_profiles_equal_three_shape_undominated_set": selected_ids == expected_ids,
        "nine_two_pool_actions": len(actions) == int(protocol["profile_action"]["action_count"]) == 9,
        "all_profiles_have_equal_area": all(int(item["n_prb"]) * int(item["n_symbols"]) == 24 for item in profiles),
        "all_homogeneous_profiles_pack_24": set(homogeneous_capacity.values()) == {24},
        "all_action_packings_are_overlap_free": all(item["no_overlap"] for item in placement_rows),
        "selector_component_below_reserved_cap": projections["full_9_by_9_two_step_seconds_per_1005_epoch_replay_with_2x_safety"] <= cap,
        "business_and_training_locked": (
            not protocol["cost_and_execution"]["formal_business_execution_authorized"]
            and not protocol["cost_and_execution"]["channel_draws_authorized"]
            and protocol["cost_and_execution"]["training_updates"] == 0
            and protocol["cost_and_execution"]["evaluation_or_confirmation_accesses"] == 0
            and protocol["cost_and_execution"]["business_endpoint_reads_under_this_protocol"] == 0
        ),
    }
    if not all(checks.values()):
        raise AssertionError(f"profile E1 cost preflight failed: {checks}")

    result = {
        "schema": "jf-r20-channel-aware-profile-e1-cost-preflight-v1",
        "decision": "PASS_TWO_POOL_PROFILE_ACTION_AND_COMPONENT_COST__BLOCK_CHANNEL_KERNEL_AND_INTEGRATED_E1_COST",
        "scientific_scope": "target-blind action geometry and selector-component cost only; no adaptive, VQ, learning or RL value",
        "checks": checks,
        "action_count": len(actions),
        "actions": [list(action) for action in actions],
        "homogeneous_capacity": homogeneous_capacity,
        "mixed_fixture_placements": placement_rows,
        "first_start_endpoint_by_profile": {
            item["id"]: first_start_endpoint(item, protocol) for item in profiles
        },
        "benchmark": {
            "iterations": iterations,
            "fixture_requests": len(requests),
            "one_step_full_bank_measured_seconds": one_step_seconds,
            "two_step_full_tree_measured_seconds": two_step_seconds,
            "projections": projections,
            "component_cap_seconds": cap,
        },
        "remaining_blocks": protocol["cost_and_execution"]["remaining_entry_conditions"],
        "execution": {
            "wall_clock_seconds": time.perf_counter() - started,
            "channel_draws": 0,
            "business_replays": 0,
            "business_endpoint_reads": 0,
            "controller_business_evaluations": 0,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--separability", type=Path, default=DEFAULT_SEPARABILITY)
    parser.add_argument("--compatibility", type=Path, default=DEFAULT_COMPATIBILITY)
    parser.add_argument("--link", type=Path, default=DEFAULT_LINK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(
        args.protocol.resolve(), args.separability.resolve(), args.compatibility.resolve(),
        args.link.resolve(), args.output.resolve(),
    )
    print(json.dumps({
        "decision": result["decision"],
        "checks": result["checks"],
        "action_count": result["action_count"],
        "homogeneous_capacity": result["homogeneous_capacity"],
        "first_start_endpoint_by_profile": result["first_start_endpoint_by_profile"],
        "benchmark": result["benchmark"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
