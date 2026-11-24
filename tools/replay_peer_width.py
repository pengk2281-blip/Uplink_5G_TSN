"""Account complete grants and deliveries under two-DCI public width allocation.

The second grant always follows the original waiting order. Its location and width
may change; the public menu is never ranked on the simulator's private queues.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import heapq
import json
from pathlib import Path

from tools import prepare_vehicle_workcell_peer as source
from tools import replay_vehicle_workcell_peer as peer
from tools import replay_workcell_gateways as radio
from tools.replay_workcell_service_debt import GrantDemand, net_capacity


ROOT = peer.DEFAULT_ROOT.parent / "vehicle_workcell_width_v1"
POLICIES = ("whole", "sized", "fit", "share")
PRBS = 106
DATA_SYMBOLS = 12
CCE_PER_DCI = 4


class Demand(GrantDemand):
    """Append-only public commitments; range sums are in usable IP bytes."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.starts = []

    def commit_capacity(self, start, capacity):
        assert not self.starts or self.starts[-1] < start
        self.starts.append(start)
        super().commit_capacity(start, capacity)

    def uncovered(self, release, required):
        index = bisect_left(self.starts, release)
        issued_since = self.capacity_by_serial[-1] - self.capacity_by_serial[index]
        return max(0, required - issued_since)


@dataclass
class Grant:
    batch: int
    order: int
    pos: int
    gateway: int
    first_prb: int
    width: int
    min_width: int
    capacity_IP_B: int
    target_IP_B: int
    estimate_IP_B: int
    periodic_floor_IP_B: int
    kind: str
    report_public_ns: int
    sr_sample_ns: int
    bsr_sample_ns: int
    bsr_bin: int | None
    bsr_serial: int
    issued_before: int
    positive_candidates_mask: int


def current_periodic(gw, cut, phase):
    if gw < source.VEHICLE_OFFSET:
        first, period, ttl, size = radio.SECOND, 60 * radio.SECOND, 500 * radio.MS, peer.PRESS_BYTES
    else:
        first, period, ttl, size = phase, source.VEHICLE_PERIOD, 100 * radio.MS, peer.VEHICLE_BYTES
    last = min(cut, radio.SOURCE_END - 1)
    if last < first:
        return None, 0
    release = first + (last - first) // period * period
    return (release, size) if cut < release + ttl else (None, 0)


def minimum_widths(mcs):
    capacities = [0] + [net_capacity(w, mcs) for w in range(1, PRBS + 1)]
    assert all(a <= b for a, b in zip(capacities, capacities[1:])) and capacities[1] > 0
    return capacities


def public_grant(state, gw, batch, order, capacities, phase, candidates, event_only_probe=None):
    cut = batch * radio.PERIOD
    estimate, kind = state.estimate()
    if event_only_probe is None:
        release, size = current_periodic(gw, cut, phase)
        floor = state.uncovered(release, size) if size else 0
        regular = 1028 if gw < source.VEHICLE_OFFSET else peer.VEHICLE_BYTES
    else:
        floor, regular = 0, event_only_probe
    if kind == "sr":
        # An SR identifies the requester, not the private packet size.
        target, public = max(regular, floor), state.sr_public
    else:
        target, public = max(estimate, floor), state.bsr_public
    assert 0 <= public < cut
    desired = min(PRBS, bisect_left(capacities, target, lo=1))
    return Grant(batch, order, order, gw, 0, desired, desired, capacities[desired], target,
                 estimate, floor, kind, public, state.sr_sample, state.bsr_sample,
                 state.index, state.bsr_serial, state.issued, radio.mask(candidates))


def schedule(states, batch, policy, capacities, phase):
    grants = []
    cut = batch * radio.PERIOD
    for order in (0, 1):
        candidates = radio.eligible(states, 2 * batch + order, "history")
        if not candidates:
            continue
        gw = candidates[0]
        state = states[gw]
        grant = public_grant(state, gw, batch, order, capacities, phase, candidates)
        desired = grant.min_width
        width = PRBS if policy == "whole" else desired
        pos, first = order, 0
        if order == 1 and grants and policy in ("fit", "share"):
            primary = grants[0]
            free = PRBS - primary.width
            if gw != primary.gateway and free > 0 and (desired <= free or policy == "share"):
                width = min(desired, free)
                pos, first = 0, primary.width
        grant.pos, grant.first_prb, grant.width, grant.capacity_IP_B = pos, first, width, capacities[width]
        grants.append(grant)
        state.commit_capacity(cut + radio.POSITION_OFFSETS[pos], grant.capacity_IP_B)
    return grants


def simulate(records, capacities, phase, policy, journal, horizon=radio.DRAIN_END,
             scheduler=schedule, demand_class=Demand, gateways=peer.GATEWAYS):
    data = radio.DataPlane(records, gateways)
    states = [demand_class(capacities[-1]) for _ in range(gateways)]
    feedback = []
    counts = Counter()
    batch = 0
    while batch * radio.PERIOD < horizon:
        cut = batch * radio.PERIOD
        while feedback and feedback[0][0] < cut:
            public, sample, gw, kind, serial, value = heapq.heappop(feedback)
            states[gw].observe(public, sample, kind, serial, value)
        data.release(cut)
        grants = scheduler(states, batch, policy, capacities, phase)
        if not (grants or feedback or any(any(pair) for pair in data.bytes)):
            # Only jump through a provably idle interval after the schedule was
            # chosen. The scheduler itself never receives the next source time.
            stop = min(horizon, data.future[0].born if data.future else horizon) // radio.PERIOD
            if stop > batch:
                batch = stop
                continue
        for pos, offset in enumerate(radio.POSITION_OFFSETS):
            start = cut + offset
            ready = start + radio.SLOT + radio.FEEDBACK
            data.release(start)
            for grant in grants:
                if grant.pos != pos:
                    continue
                gw = grant.gateway
                used = data.serve(gw, grant.capacity_IP_B, ready)
                counts["grants"] += 1
                counts["PUSCH_PRB_symbols_granted"] += grant.width * DATA_SYMBOLS
                counts["used_IP_B"] += used
                if used:
                    counts["nonempty_grants"] += 1
                    idx = radio.bsr_index(sum(data.bytes[gw]), 5)
                    heapq.heappush(feedback, (ready, start, gw, "bsr", grant.issued_before + 1, idx))
                else:
                    counts["empty_grants"] += 1
                if journal is not None:
                    row = vars(grant).copy()
                    row.update(cut_ns=cut, serial=grant.issued_before + 1, used_IP_B=used)
                    radio.write_line(journal, row)
        for gw, sizes in enumerate(data.bytes):
            if any(sizes):
                heapq.heappush(feedback, (cut + radio.PERIOD, cut + radio.POSITION_OFFSETS[-1],
                                          gw, "sr", states[gw].issued, 1))
                counts["positive_SR"] += 1
        batch += 1
    assert not data.future and not any(any(pair) for pair in data.bytes)
    assert counts["used_IP_B"] == sum(m.radio_bytes for m in records)
    counts.update(CCE_charged=CCE_PER_DCI * counts["grants"],
                  BSR_B_in_TB=2 * counts["nonempty_grants"],
                  PUCCH_SR_PRB_symbols_reserved=batch * gateways * 2,
                  PUSCH_PRB_symbols_available=batch * 2 * PRBS * DATA_SYMBOLS,
                  CCE_available=batch * 2 * CCE_PER_DCI)
    for name in ("empty_grants", "nonempty_grants", "positive_SR"):
        counts[name] += 0
    return radio.endpoints(records, data.packets), counts


def run(root, label, profile, policy):
    folder = root / profile / label / policy
    folder.mkdir(parents=True, exist_ok=True)
    mcs, peak = peer.PROFILES[profile]
    capacities = minimum_widths(mcs)
    assert capacities[-1] == peak
    records = source.load_source(label)
    with ExitStack() as stack:
        grants = peer.compressed(stack, folder, "grants.jsonl.gz")
        rows, costs = simulate(records, capacities, source.load_phase(label), policy, grants)
        messages = peer.compressed(stack, folder, "messages.jsonl.gz")
        scored = {}
        for msg in records:
            row = rows[msg.key]
            public = row["last_packet_port_ns"]
            end_radio = public - radio.FEEDBACK
            row.update(kind=msg.kind, ip_B=msg.radio_bytes, radio_end_ns=end_radio,
                       result_public_ns=public, radio_grant_start_ns=end_radio - radio.SLOT)
            radio.write_line(messages, row)
            if msg.born >= 0:
                totals = scored.setdefault(msg.kind, Counter())
                totals["total"] += 1
                totals["timely"] += row["timely"]
    if policy == "whole":
        old = peer.DEFAULT_ROOT / profile / label / "wait"
        with gzip.open(old / "messages.jsonl.gz", "rt", encoding="utf-8") as fp:
            old_rows = {r["id"]: r for r in map(json.loads, fp)}
        assert rows == old_rows
        old_costs = json.loads((old / "summary.json").read_text(encoding="utf-8"))["costs"]
        assert all(old_costs[k] == n for k, n in costs.items())
    summary = dict(segment=label, profile=profile, policy=policy, scored=scored, costs=costs,
                   carried_ids=[m.key for m in records if m.born < 0])
    with (folder / "summary.json").open("x", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(profile, label, policy, json.dumps(costs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--profile", choices=peer.PROFILES)
    parser.add_argument("--segment", choices=("q1", "q3"))
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    selected = (args.profile, args.segment, args.policy)
    if args.all and not any(selected):
        for profile in peer.PROFILES:
            for segment in ("q1", "q3"):
                for policy in POLICIES:
                    run(args.out, segment, profile, policy)
    elif all(selected) and not args.all:
        run(args.out, args.segment, args.profile, args.policy)
    else:
        parser.error("choose --all or specify a profile, segment and policy")


if __name__ == "__main__":
    main()
