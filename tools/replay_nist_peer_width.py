"""Paired foreground schedules under an identical ledger of NIST radio commitments."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

from tools import nist_width_background as background
from tools import replay_peer_width as width
from tools.replay_peer_width import peer, radio, source

ROOT = width.ROOT.parent / "vehicle_workcell_nist_width_v1"


class Demand(width.Demand):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.last_empty = -1

    def observe(self, public_ns, sample_ns, kind, serial, value):
        super().observe(public_ns, sample_ns, kind, serial, value)
        if kind == "bsr" and value == 0:
            self.last_empty = max(self.last_empty, sample_ns)


@dataclass(frozen=True)
class Obligation:
    release: int | None
    due: int | None
    future: int
    interval: int
    ttl: int
    size: int
    uncovered: int


def obligation(state, gw, phase, cut):
    if gw < source.VEHICLE_OFFSET:
        first, interval, ttl, size = radio.SECOND, 60 * radio.SECOND, 500 * radio.MS, peer.PRESS_BYTES
    else:
        first, interval, ttl, size = phase, source.VEHICLE_PERIOD, 100 * radio.MS, peer.VEHICLE_BYTES
    last_birth = min(cut, radio.SOURCE_END - 1)
    if last_birth < first:
        return Obligation(None, None, first, interval, ttl, size, 0)
    release = first + (last_birth - first) // interval * interval
    due = release + ttl
    outstanding = state.uncovered(release, size) if due > cut else 0
    return Obligation(release, due, release + interval, interval, ttl, size, outstanding)


def required_grants(contracts, deadline, capacity):
    count = 0
    for c in contracts:
        if c.due is not None and c.due <= deadline:
            count += (c.uncovered + capacity - 1) // capacity
        latest_release = min(deadline - c.ttl, radio.SOURCE_END - 1)
        if c.future <= latest_release:
            releases = 1 + (latest_release - c.future) // c.interval
            count += releases * ((c.size + capacity - 1) // capacity)
    return count


def rank(states, candidates, phase, cut, full_capacity, later_now, history, event_only=()):
    contracts = {gw: obligation(state, gw, phase, cut)
                 for gw, state in enumerate(states) if gw not in event_only}
    old = [gw for gw in candidates if gw in contracts and contracts[gw].uncovered]
    fresh = []
    for gw in candidates:
        if gw in event_only:
            fresh.append(gw)
            continue
        release = contracts[gw].release
        state = states[gw]
        if state.estimate()[1] == "sr" and (release is None or
                (state.last_empty >= 0 and release <= state.last_empty < state.sr_sample)):
            fresh.append(gw)
    assert set(old).isdisjoint(fresh)
    recent_available, recent_batches = history
    note = dict(wait_first=candidates[0], old_mask=radio.mask(old), fresh_mask=radio.mask(fresh),
                history_available_DCI=recent_available, history_batches=recent_batches,
                pressure_due_ns=None, needed_DCI=None, projected_DCI_after_yield=None)
    for due in sorted({contracts[gw].due for gw in old}):
        required = required_grants(contracts.values(), due, full_capacity)
        earliest = radio.POSITION_OFFSETS[0] + radio.SLOT + radio.FEEDBACK
        future_batches = max(0, (due - cut - earliest - 1) // radio.PERIOD)
        available = later_now + future_batches * recent_available // recent_batches
        note.update(pressure_due_ns=due, needed_DCI=required, projected_DCI_after_yield=available)
        if required > available:
            gw = min((gw for gw in old if contracts[gw].due <= due), key=lambda gw: contracts[gw].due)
            return gw, "protect", note
    if old and fresh:
        return fresh[0], "release_to_request", note
    return candidates[0], "wait", note


class Controller:
    def __init__(self, calendar, eligibility=radio.eligible, event_probes=None):
        self.calendar = calendar
        self.eligibility = eligibility
        self.event_probes = {} if event_probes is None else event_probes
        self.counts = Counter()

    def __call__(self, states, batch, policy, capacities, phase):
        external = self.calendar.get(batch, (0, 0))
        occupied = list(external)
        external_dci = sum(bool(w) for w in external)
        recent = min(batch, source.VEHICLE_PERIOD // radio.PERIOD)
        cut = batch * radio.PERIOD
        grants = []
        history = None
        for order in range(external_dci, 2):
            candidates = self.eligibility(states, 2 * batch + order, "history")
            if not candidates:
                break
            if policy == "progress":
                if history is None:
                    available = sum(2 - sum(bool(w) for w in self.calendar.get(b, (0, 0)))
                                    for b in range(batch - recent, batch))
                    history = (available, recent) if recent else (2, 1)
                gw, reason, note = rank(states, candidates, phase, cut, capacities[-1],
                                        1 - order, history, self.event_probes)
            else:
                gw, reason, note = candidates[0], "wait", dict(wait_first=candidates[0])
            grant = width.public_grant(states[gw], gw, batch, order, capacities, phase, candidates,
                                       self.event_probes.get(gw))
            for pos in (0, 1):
                if occupied[pos] + grant.width <= width.PRBS and not any(
                        prior.pos == pos and prior.gateway == gw for prior in grants):
                    break
            else:
                raise AssertionError("No slot can fit this grant under the common two-DCI budget")
            grant.pos, grant.first_prb = pos, occupied[pos]
            grant.reason, grant.decision, grant.external_widths = reason, note, external
            occupied[pos] += grant.width
            states[gw].commit_capacity(cut + radio.POSITION_OFFSETS[pos], grant.capacity_IP_B)
            grants.append(grant)
            self.counts[reason] += 1
            if gw != candidates[0]:
                self.counts["overrides_" + reason] += 1
        return grants


def feedback_rows(records, rows):
    for msg in records:
        row = rows[msg.key]
        public = row["last_packet_port_ns"]
        radio_end = public - radio.FEEDBACK
        row.update(kind=msg.kind, ip_B=msg.radio_bytes, radio_end_ns=radio_end,
                   result_public_ns=public, radio_grant_start_ns=radio_end-radio.SLOT)
        yield row


def run(root, segment, profile, policy, calendar, regression=False):
    records = source.load_source(segment)
    capacities = width.minimum_widths(peer.PROFILES[profile][0])
    engine = Controller(calendar)
    folder = root / profile / segment / policy
    with ExitStack() as stack:
        if regression:
            journal = None
        else:
            folder.mkdir(parents=True, exist_ok=True)
            journal = peer.compressed(stack, folder, "grants.jsonl.gz")
        rows, costs = width.simulate(records, capacities, source.load_phase(segment), policy, journal,
                                     scheduler=engine, demand_class=Demand)
        scored = Counter()
        if regression:
            folder = width.ROOT / profile / segment / "fit"
            with gzip.open(folder / "messages.jsonl.gz", "rt", encoding="utf-8") as stream:
                archived = {r["id"]: r for r in map(json.loads, stream)}
            for row in feedback_rows(records, rows):
                assert archived.pop(row["id"]) == row
            assert not archived
            assert costs == json.loads((folder / "summary.json").read_text(encoding="utf-8"))["costs"]
            return
        messages = peer.compressed(stack, folder, "messages.jsonl.gz")
        for row in feedback_rows(records, rows):
            radio.write_line(messages, row)
            if row["born_ns"] >= 0 and row["timely"]:
                scored[row["kind"]] += 1
    with (folder / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(dict(profile=profile, segment=segment, arm=policy, costs=costs, timely=scored,
                       reasons=engine.counts, carried_ids=[m.key for m in records if m.born < 0]), f, indent=2)
    print(profile, segment, policy, dict(scored), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--regression", action="store_true", help="check unoccupied fit against the archive")
    args = parser.parse_args()
    for profile in peer.PROFILES:
        calendar = {} if args.regression else background.load_calendar(args.out, profile)
        for segment in ("q1", "q3"):
            for policy in (("fit",) if args.regression else ("fit", "progress")):
                run(args.out, segment, profile, policy, calendar, args.regression)
    if args.regression:
        print("All four empty-background fit controls match the archived messages and costs.")


if __name__ == "__main__":
    main()
