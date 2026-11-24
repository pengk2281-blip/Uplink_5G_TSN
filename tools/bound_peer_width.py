"""Optimistic area required by the measured per-message contracts in the peer-width replay."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

from tools import prepare_vehicle_workcell_peer as source
from tools import replay_workcell_gateways as core
from tools.replay_workcell_service_debt import net_capacity


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/vehicle_workcell_width_v1"


def service_groups(records, starts):
    """Independent components of overlapping possible PUSCH starts for each UE."""
    windows = defaultdict(list)
    for msg in records:
        if msg.born < 0 or msg.kind == "ACK":
            continue
        first = bisect_left(starts, msg.born)
        last = bisect_right(starts, msg.deadline - core.SLOT) - 1
        if first > last:
            raise ValueError(f"Message {msg.key} has no transmission slot in its source window")
        windows[msg.gateway].append((first, last, msg.radio_bytes))
    groups = {}
    for gw, messages in windows.items():
        combined = []
        for first, last, size in sorted(messages):
            if not combined or first > combined[-1][0]:
                combined.append([last, size, 1])
            else:
                group = combined[-1]
                group[0] = max(group[0], last)
                group[1] += size
                group[2] += 1
        groups[gw] = combined
    return groups


def byte_envelope(mcs, required):
    """Max IP bytes in arbitrary grants of total width <= r; ignores time and CCEs."""
    capacities = [net_capacity(w, mcs) for w in range(1, 107)]
    best = [0]
    while best[-1] < required:
        area = len(best)
        best.append(max(best[area - width] + capacities[width - 1]
                        for width in range(1, min(area, 106) + 1)))
    assert all(a <= b for a, b in zip(best, best[1:]))
    return best


def compute():
    starts = [cut + offset for cut in range(0, core.DRAIN_END, core.PERIOD)
              for offset in core.POSITION_OFFSETS]
    output = {}
    for segment in ("q1", "q3"):
        groups = service_groups(source.load_source(segment), starts)
        for profile, mcs in (("wide", 28), ("matched", 20)):
            envelope = byte_envelope(mcs, max(size for rows in groups.values() for _, size, _ in rows))
            by_ue = {}
            for gw, rows in sorted(groups.items()):
                by_ue[gw] = {
                    "messages": sum(n for _, _, n in rows), "disjoint_windows": len(rows),
                    "ip_bytes": sum(size for _, size, _ in rows),
                    "minimum_PRB_symbols": 12 * sum(bisect_left(envelope, size) for _, size, _ in rows),
                }
            output.setdefault(profile, {})[segment] = {
                "by_ue": by_ue, "lower_bound_PRB_symbols": sum(g["minimum_PRB_symbols"] for g in by_ue.values())
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    answer = compute()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "area_lower_bound.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")
    for profile, segments in answer.items():
        print(profile, {s: v["lower_bound_PRB_symbols"] for s, v in segments.items()})
