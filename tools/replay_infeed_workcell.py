"""Run the fixed two-segment infeed comparison, including its baseline stop rule."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path

from tools import prepare_infeed_workcell as incoming
from tools import replay_nist_peer_width as previous
from tools.replay_peer_width import peer, radio, source


ROOT = previous.ROOT.parent / "vehicle_workcell_infeed_v1"
# In each line insert its infeed gateway adjacent to the first of its three presses.
RING = (0, 14, 1, 2, 3, 15, 4, 5, 6, 16, 7, 8, 9, 10, 11, 12, 13)
EVENT_PROBES = {gw: 2 * (40 + radio.mira.UDP_IPV4) for gw in (14, 15, 16)}
EVENT_TYPES = ("FeedRequest", "PressState", "TransportCompleted")


def candidates(states, slot, policy):
    assert policy == "history" and len(states) == len(RING)
    start = RING.index(slot % peer.GATEWAYS)
    ordered = (gw for gw in RING[start:] + RING[:start] if states[gw].estimate()[0])
    return sorted(ordered, key=lambda gw: states[gw].priority_time())


def simulate_segment(root, segment, policy, calendar, regression=False):
    records = list(source.load_source(segment))
    if not regression:
        records.extend(incoming.load_extra(root, segment))
        records.sort(key=lambda m: (m.born, m.key))
    assert len({m.key for m in records}) == len(records)
    capacities = previous.width.minimum_widths(peer.PROFILES["wide"][0])
    controller = previous.Controller(calendar, candidates, EVENT_PROBES)
    folder = root / segment / policy
    totals = defaultdict(Counter)
    with ExitStack() as stack:
        journal = None
        if not regression:
            folder.mkdir(parents=True, exist_ok=True)
            journal = peer.compressed(stack, folder, "grants.jsonl.gz")
        rows, costs = previous.width.simulate(records, capacities, source.load_phase(segment), policy,
                                              journal, scheduler=controller, demand_class=previous.Demand,
                                              gateways=len(RING))
        if regression:
            archived = previous.ROOT / "wide" / segment / policy
            with gzip.open(archived / "messages.jsonl.gz", "rt", encoding="utf-8") as f:
                old = {r["id"]: r for r in map(json.loads, f)}
            for row in previous.feedback_rows(records, rows):
                assert row == old.pop(row["id"])
            assert not old
            original_costs = json.loads((archived / "summary.json").read_text(encoding="utf-8"))["costs"]
            original_costs["PUCCH_SR_PRB_symbols_reserved"] += 3 * 2 * (radio.DRAIN_END // radio.PERIOD)
            assert original_costs == costs
            return
        messages = peer.compressed(stack, folder, "messages.jsonl.gz")
        for row in previous.feedback_rows(records, rows):
            radio.write_line(messages, row)
            if row["born_ns"] >= 0:
                group = totals[row["kind"]]
                group["generated"] += 1
                group["timely"] += row["timely"]
    result = dict(segment=segment, policy=policy, profile="wide", costs=costs, outcomes=totals,
                  carried_ids=[m.key for m in records if m.born < 0], reasons=controller.counts)
    with (folder / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--regression", action="store_true", help="no new arrivals; match both archived rules")
    args = parser.parse_args()
    calendar = previous.background.load_calendar(previous.ROOT, "wide")
    if args.regression:
        for seg in ("q1", "q3"):
            for arm in ("fit", "progress"):
                simulate_segment(args.root, seg, arm, calendar, regression=True)
        print("Both prior schedules, endpoints and fees reproduced with the extra SR reservations.")
        return
    base = [simulate_segment(args.root, seg, "fit", calendar) for seg in ("q1", "q3")]
    late_events = sum(r["outcomes"][k]["generated"] - r["outcomes"][k]["timely"]
                      for r in base for k in EVENT_TYPES)
    if late_events:
        for seg in ("q1", "q3"):
            simulate_segment(args.root, seg, "progress", calendar)
    stage = dict(baseline_late_events=late_events, progress_executed=bool(late_events),
                 segments=["q1", "q3"], ppo_episodes=0)
    with (args.root / "stage.json").open("x", encoding="utf-8") as f:
        json.dump(stage, f, indent=2)
    print(stage)


if __name__ == "__main__":
    main()
