"""Offline necessary control-opportunity bound for on-time press statistics.

An application message can use only PUSCH starts after its release and before
its final possible radio-to-port transfer. Timing, bandwidth and information
are otherwise deliberately relaxed to give the foreground an optimistic bound.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path

from tools import nist_width_background as background
from tools import prepare_vehicle_workcell_peer as source
from tools import replay_peer_width as width
from tools import replay_workcell_gateways as radio


def possible_slot_range(message, starts):
    first = bisect_left(starts, message.born)
    # The last application bit needs positive time on the egress after the
    # final radio block reaches that port. Do not impose a full frame guard.
    after = bisect_left(starts, message.due - radio.SLOT - radio.FEEDBACK)
    assert first < after
    return first, after - 1


def mandatory_vehicles(vehicle_ranges, first_batch, last_batch):
    """Count non-shareable grants on each UE, ignoring all private information.

    Only include messages for which EVERY possible start uses a DCI in the
    tested batch interval. Disjoint slot windows of a single UE require
    distinct grants. Overlapping windows may share a transport block.
    """
    counts = Counter()
    for gw, windows in vehicle_ranges.items():
        end = -1
        for first, last in windows:  # ordered by latest possible slot
            if first // 2 < first_batch or last // 2 > last_batch:
                continue
            if first > end:
                counts[gw] += 1
                end = last
    return dict(sorted(counts.items()))


def bound_segment(profile, segment, records, starts, calendar, capacities):
    waves = defaultdict(list)
    cars = defaultdict(list)
    for msg in records:
        if msg.kind == "PressStatistics":
            waves[msg.born].append(msg)
        elif msg.kind == "AGVStatusReport":
            cars[msg.gateway].append(possible_slot_range(msg, starts))
    for windows in cars.values():
        windows.sort(key=lambda pair: pair[1])
    assert len(cars) == 5 and len(waves) == 10
    out = []
    for born, messages in sorted(waves.items()):
        assert len({m.gateway for m in messages}) == len(messages) == 9
        assert len({(m.due, m.radio_bytes) for m in messages}) == 1
        first, last = possible_slot_range(messages[0], starts)
        first_batch, last_batch = first // 2, last // 2
        free_instruction_capacities = []
        charged_bg = 0
        usable_starts = 0
        for batch in range(first_batch, last_batch + 1):
            bg = calendar.get(batch, (0, 0))
            bg_grants = sum(w > 0 for w in bg)
            charged_bg += bg_grants
            n = 2 - bg_grants
            # With n>1 and just one usable slot we intentionally allow full
            # capacity on each DCI. This can only overstate attainable service.
            offered = [capacities[width.PRBS - reserved] for pos, reserved in enumerate(bg)
                       if first <= 2 * batch + pos <= last]
            usable_starts += sum(c > 0 and n > 0 for c in offered)
            free_instruction_capacities.extend([max(offered)] * n)
        vehicle = mandatory_vehicles(cars, first_batch, last_batch)
        min_vehicle_dci = sum(vehicle.values())
        # Count even unusable positions for possible vehicle service outside
        # the press slot range but inside the same batch. In the archived
        # calendar the nine reports' radio-window batches have both positions.
        free_dci = 2 * (last_batch - first_batch + 1) - charged_bg
        assert free_dci == len(free_instruction_capacities)
        payload = messages[0].radio_bytes
        min_report_dci = (payload + capacities[-1] - 1) // capacities[-1]
        n_press = max(0, free_dci - min_vehicle_dci)
        # Assign to press the largest capacities; allow cars to occupy all other
        # controls even if the actual widths or feedback would preclude it.
        optimistic_bytes = sum(sorted(free_instruction_capacities, reverse=True)[:n_press])
        upper = min(9, n_press // min_report_dci, optimistic_bytes // payload)
        if usable_starts < min_report_dci:  # the same UE can use only one grant per slot
            upper = 0
        out.append(dict(
            generation_ns=born, deadline_ns=messages[0].due,
            report_ids=[m.key for m in messages], first_batch=first_batch,
            last_batch=last_batch, first_slot=first, last_slot=last,
            usable_starts_for_any_single_press_UE_upper=usable_starts,
            press_report_IP_B=payload, slot_capacity_peak_IP_B=capacities[-1],
            min_DCI_per_press=min_report_dci, min_DCI_for_nine_presses=9 * min_report_dci,
            background_DCI=charged_bg, foreground_DCI_upper=free_dci,
            indispensable_vehicle_DCI_by_gateway=vehicle, min_vehicle_DCI=min_vehicle_dci,
            vehicles_alone_exceed_control_upper=free_dci < min_vehicle_dci,
            max_press_IP_B_if_vehicles_timely=optimistic_bytes,
            max_timely_presses_if_vehicles_timely=upper,
            min_missed_presses_if_vehicles_timely=9 - upper,
            conclusion="joint_contract_impossible" if upper < 9 else "not_excluded_by_bound"))
    return dict(profile=profile, segment=segment, waves=out,
                min_missed_presses_if_vehicles_timely=sum(w["min_missed_presses_if_vehicles_timely"] for w in out),
                waves_excluding_joint_contract=sum(w["max_timely_presses_if_vehicles_timely"] < 9 for w in out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=background.ROOT)
    args = parser.parse_args()
    starts = [batch * radio.PERIOD + offset for batch in range(radio.DRAIN_END // radio.PERIOD)
              for offset in radio.POSITION_OFFSETS]
    result = {}
    for profile, (mcs, peak) in width.peer.PROFILES.items():
        calendar = background.load_calendar(args.out, profile)
        capacities = width.minimum_widths(mcs)
        assert capacities[-1] == peak
        result[profile] = {
            segment: bound_segment(profile, segment, source.load_source(segment), starts, calendar, capacities)
            for segment in ("q1", "q3")
        }
    (args.out / "control_bound.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for profile, segments in result.items():
        for segment, detail in segments.items():
            print(profile, segment, detail["waves_excluding_joint_contract"],
                  detail["min_missed_presses_if_vehicles_timely"],
                  [w["foreground_DCI_upper"] for w in detail["waves"]],
                  [w["min_vehicle_DCI"] for w in detail["waves"]],
                  [w["max_timely_presses_if_vehicles_timely"] for w in detail["waves"]])


if __name__ == "__main__":
    main()
