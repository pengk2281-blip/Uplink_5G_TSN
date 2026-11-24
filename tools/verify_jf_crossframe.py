"""Independently reconcile the registered cross-frame run's saved IDs, clocks and budgets."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import periodic_calendar


DIRECTORY = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/jf_crossframe_budget_v1"
ARMS = ("packed", "clock", "online")
HORIZON = 1003
RADIO_DECODED = {"on_time", "late", "cqf_buffer_overflow"}
PAIRS = {68491101 + i: ("beta", 78491101 + i) for i in range(8)}
PAIRS.update({68491201 + i: ("poisson", 78491201 + i) for i in range(4)})


def check(ok, description):
    if not ok:
        raise ValueError(description)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify(directory):
    protocol = (directory / "PROTOCOL.md").read_bytes()
    registered = json.loads((directory / "registration.json").read_text(encoding="utf-8"))
    check(hashlib.sha256(protocol).hexdigest() == registered["protocol_sha256"],
          "Protocol does not match its registration")
    pairs = json.loads((directory / "pairs.json").read_text(encoding="utf-8"))
    check(len(pairs) == len(PAIRS), "Incorrect pair count")
    by_seed = {p["source_seed"]: p for p in pairs}
    check(set(by_seed) == set(PAIRS), "Incorrect registered seeds")
    public_jobs = {m.mid: m for m in periodic_calendar()}
    period_ids = set(public_jobs)
    seen_periods = defaultdict(set)
    seen_events = defaultdict(set)
    delivered = defaultdict(set)
    successes = Counter()
    max_delay = {}
    radio_failures = defaultdict(set)
    online_decoded = Counter()
    actual_misses = 0
    for row in rows(directory / "messages.jsonl.gz"):
        seed, mid, ue = row["seed"], row["mid"], row["ue"]
        generated, deadline = row["generated_ns"], row["deadline_ns"]
        check(seed in by_seed and set(row["outcomes"]) == set(ARMS), f"Unknown arm/seed {seed}")
        if row["kind"] == "periodic":
            seen = seen_periods[seed]
            msg = public_jobs[mid]
            check((ue, generated, deadline) == (msg.ue, msg.generated_ns, generated + 4_000_000)
                  and deadline == msg.deadline_ns, f"Changed public contract {seed}/{mid}")
        else:
            check(row["kind"] == "event" and deadline - generated == 2_000_000,
                  f"Changed event contract {seed}/{mid}")
            seen = seen_events[seed]
        check(mid not in seen, f"Duplicate source ID {seed}/{mid}")
        seen.add(mid)
        for arm, (completion, reason) in row["outcomes"].items():
            timely = completion is not None and completion <= deadline
            check((reason == "on_time") == timely and
                  (reason == "late") == (completion is not None and completion > deadline)
                  and (completion is None or completion >= generated), f"Endpoint identity {seed}/{arm}/{mid}")
            if row["kind"] == "periodic":
                actual_misses += int(not timely)
                successes[seed, arm, ue] += int(timely)
                if completion is not None:
                    key = (seed, arm, ue)
                    max_delay[key] = max(max_delay.get(key, 0), completion - generated)
                if reason == "sinr":
                    radio_failures[seed, arm].add(mid)
            else:
                if timely:
                    delivered[seed, arm].add(mid)
                if arm == "online" and reason in RADIO_DECODED:
                    frame, slot = air.access_frame_slot(generated)
                    online_decoded[seed, frame, slot] += 1

    frame_counts = Counter()
    observations = defaultdict(dict)
    assigned = defaultdict(set)
    groups = Counter()
    for row in rows(directory / "frames.jsonl.gz"):
        seed, frame = row["seed"], row["frame"]
        check(seed in by_seed and frame_counts[seed] == frame, f"Missing frame {seed}/{frame}")
        frame_counts[seed] += 1
        expected_previous = {int(k): v for k, v in row["previous_open_decodes"].items()}
        check(expected_previous == observations[seed], f"Noncausal/missing feedback {seed}/{frame}")
        check(set(row["grants"]) == set(ARMS), f"Incomplete arm schedule {seed}/{frame}")
        for arm, grants in row["grants"].items():
            check(len({t for t, _ in grants}) == len(grants), f"Duplicate tile {seed}/{arm}/{frame}")
            per_slot = Counter()
            for tile, mid in grants:
                slot = tile // air.RBS
                check(0 <= tile < air.DATA_SLOTS * air.RBS and mid in public_jobs,
                      f"Illegal grant {seed}/{arm}/{frame}/{tile}")
                check(mid not in assigned[seed, arm] and
                      public_jobs[mid].ready_ns <= frame * air.FRAME_NS + slot * air.SLOT_NS,
                      f"Premature or repeated grant {seed}/{arm}/{mid}")
                assigned[seed, arm].add(mid)
                per_slot[slot] += 1
            check(all(n <= 3 for n in per_slot.values()), f"Exceeded 3 packets per group {seed}/{arm}/{frame}")
            groups[seed, arm] += len(per_slot)
            if arm == "online":
                expected = [None if s in per_slot else online_decoded[seed, frame, s]
                            for s in range(air.DATA_SLOTS)]
                check(row["observed_decodes"] == expected, f"Radio feedback mismatch {seed}/{frame}")
                observations[seed] = {s: n for s, n in enumerate(expected) if n is not None}

    flow_totals = Counter(m.ue for m in public_jobs.values())
    for seed, pair in by_seed.items():
        check((pair["family"], pair["radio_seed"]) == PAIRS[seed], f"Unregistered family/radio {seed}")
        check(frame_counts[seed] == HORIZON and seen_periods[seed] == period_ids, f"Incomplete source {seed}")
        check(len(seen_events[seed]) == pair["event_total"], f"Event denominator {seed}")
        if pair["family"] == "beta":
            check(len(seen_events[seed]) == 10_000, f"Beta event denominator {seed}")
        check(set(pair["arms"]) == set(ARMS), f"Incorrect arms {seed}")
        for arm, info in pair["arms"].items():
            label = f"{seed}/{arm}"
            check(assigned[seed, arm] == period_ids and len(period_ids) == 1757, f"Missing grants {label}")
            check(groups[seed, arm] == 616 == info["protected_groups"], f"Protection budget {label}")
            check(len(delivered[seed, arm]) == info["event_timely"], f"Event outcome summary {label}")
            coverage = info["coverage"]
            check(coverage["examined"] == 1757 and
                  coverage["wireless_failures"] == len(radio_failures[seed, arm]), f"Coverage ledger {label}")
            costs = info["costs"]
            expected_costs = dict(data_rb_slots=16 * HORIZON, muted_rb_slots=707, periodic_first=1757,
                                  gf_open_rb_slots=16 * HORIZON - 2464, signaling_slots=3 * HORIZON,
                                  directed_grants=1757, directed_result_entries=1757,
                                  frame_configurations=HORIZON, group_summary_reports=HORIZON)
            check(all(costs[k] == v for k, v in expected_costs.items()), f"Resource ledger {label}")
            check(costs["gf_attempts"] + costs["gf_blocked"] == pair["event_total"], f"Attempt ledger {label}")
            check(set(info["flows"]) == {str(ue) for ue in flow_totals}, f"Missing flow {label}")
            for ue, generated in flow_totals.items():
                flow = info["flows"][str(ue)]
                check(flow["generated"] == generated and flow["timely"] == successes[seed, arm, ue]
                      and flow["max_delay_ns"] == max_delay.get((seed, arm, ue)), f"Flow summary {label}/{ue}")

    recorded = set()
    for row in rows(directory / "changed_ids.jsonl.gz"):
        seed, reference, target = row["seed"], row["reference"], row["target"]
        key = (seed, frozenset((reference, target)))
        check(seed in by_seed and reference in ARMS and target in ARMS and reference != target and
              key not in recorded, f"Duplicate/invalid contrast {key}")
        recorded.add(key)
        a, b = delivered[seed, reference], delivered[seed, target]
        for field, expected in (("rescued", b - a), ("displaced", a - b)):
            ids = row[field]
            check(len(ids) == len(expected) and set(ids) == expected, f"Incorrect {field}: {key}")
    check(recorded == {(seed, frozenset(arms)) for seed in by_seed for arms in combinations(ARMS, 2)},
          "Missing seed/arm contrasts")
    return dict(verified_seed_pairs=len(by_seed), verified_arms=len(ARMS) * len(by_seed),
                paired_ID_contrasts=len(recorded), source_events=sum(map(len, seen_events.values())),
                periodic_deadline_misses=actual_misses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DIRECTORY)
    print(json.dumps(verify(parser.parse_args().directory), ensure_ascii=False))
