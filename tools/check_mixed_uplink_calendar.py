"""Finite industrial uplink calendar. Run from the repository with Python 3.10+."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import (
    Message, SOURCE_END, make_traffic, minimum_prbs, source_value,
)

MS = 1000  # microseconds, until egress service (nanoseconds)
CYCLE = 5 * MS
STATUS_WIRE_NS = 1360
EVENT_WIRE_NS = 2160
STATUS_GATE_NS = 10000


def forward(arrivals, gated):
    """Serialize a FIFO, allowing a start only when its whole wire time fits."""
    available = 0
    completed = {}
    for ready_us, message in sorted(arrivals):
        start = max(ready_us * 1000, available)
        width = STATUS_WIRE_NS if message.periodic else EVENT_WIRE_NS
        if gated:
            phase = (start - 500000) % (CYCLE * 1000)
            if message.periodic:
                if phase + width > STATUS_GATE_NS:
                    start += CYCLE * 1000 - phase
            elif phase < STATUS_GATE_NS:
                start += STATUS_GATE_NS - phase
            elif phase + width > CYCLE * 1000:
                start += CYCLE * 1000 - phase + STATUS_GATE_NS
        available = start + width
        completed[message] = available
    return completed


def class_forward(arrivals, gated=True):
    if not gated:
        return forward(arrivals, False)
    # Gates are disjoint and a frame starts only if it fits before its gate closes.
    # Hence serialization in either queue cannot slow a transmission in the other.
    completed = {}
    for periodic in (True, False):
        group = [(r, m) for r, m in arrivals if m.periodic == periodic]
        completed.update(forward(group, True))
    return completed


def first_request(message):
    # The SR snapshot is taken at U1 start. Release at that instant is included.
    return max(0, (message.born - 4500 + CYCLE - 1) // CYCLE)


def ready_at_slot(index):
    # Time at the egress: U slot end plus a 500 us decode/forward budget.
    return (index // 2) * CYCLE + (5000 if index % 2 == 0 else 5500)


def run_rule(events, lanes, rule="oldest", plan=None, *, trace=None):
    """Rank UE-only SR snapshots or replay a proposed schedule with the same UE executor."""
    by_ue = {ue: [] for ue in range(12, 24)}
    for m in events:
        by_ue[m.ue].append(m)
    sent = set()
    assigned = {}
    pending_since = {}
    last_rx = {}
    empty = 0
    positives = 0
    cross_packet = 0
    max_run = 0
    for cycle in range(SOURCE_END // CYCLE + 5):
        def public_key(ue):
            age_key = -pending_since[ue] if rule == "newest" else pending_since[ue]
            service_key = last_rx.get(ue, -1) if rule == "last_service" else 0
            return age_key, service_key, ue
        ranked = sorted(pending_since, key=public_key)
        if plan is None:
            grants = [(ue, cycle * 2 + rank // lanes) for rank, ue in enumerate(ranked[:2 * lanes])]
        else:
            grants = [(m.ue, s) for m, s in plan.items() if s // 2 == cycle]
        granted = {ue for ue, _ in grants}
        assert granted.issubset(pending_since) and len(granted) == len(grants)
        assert all(sum(s == slot for _, s in grants) <= lanes for slot in (2 * cycle, 2 * cycle + 1))
        for ue, slot in grants:
            pusch = ready_at_slot(slot) - 1000
            live = [m for m in by_ue[ue] if m not in sent and m.born <= pusch < m.due]
            assert len(live) <= 1
            if live:
                m = live[0]
                sent.add(m)
                assigned[m] = slot
                last_rx[ue] = ready_at_slot(slot) - 500  # observed by the next decision
                cross_packet += first_request(m) >= cycle
            else:
                empty += 1
        snapshot = cycle * CYCLE + 4500
        # Outstanding grants suppress that UE's positive SR during this occasion.
        active = [ue for ue, messages in by_ue.items() if ue not in granted
                  and any(m not in sent and m.born <= snapshot < m.due for m in messages)]
        positives += len(active)
        if trace is not None:
            trace.append((tuple(grants), tuple(sorted(active))))
        pending_since = {ue: pending_since.get(ue, cycle) for ue in active}
        for first in pending_since.values():
            max_run = max(max_run, cycle - first + 1)
    assert max_run <= 16 and not pending_since
    return assigned, empty, positives, cross_packet, max_run


def capacity_bound(events, lanes, own_request=True):
    """Maximum interval matching with either own-SR or ideal always-informed release."""
    slots = list(range(2 * (SOURCE_END // CYCLE + 5)))
    limits = {s: lanes for s in slots}
    placed = {}
    for m in sorted(events, key=lambda x: (x.due, x.ue, x.seq)):
        first = 2 * (first_request(m) + 1) if own_request else 2 * (m.born // CYCLE)
        candidates = []
        for slot in range(first, min(first + 10, len(slots))):
            completion = class_forward([(ready_at_slot(slot), m)])[m]
            if m.born <= ready_at_slot(slot) - 1000 and completion <= m.due * 1000:
                candidates.append(slot)
        for slot in candidates:
            if limits[slot]:
                limits[slot] -= 1
                placed[m] = slot
                break
    return placed


def assess(profile, seed, mcs, stream=None):
    periodic, events = make_traffic(profile, seed)
    sp, _ = minimum_prbs(mcs, 100)
    ep, _ = minimum_prbs(mcs, 200)
    lanes = (51 - 3 * sp) // ep
    period_arrivals = []
    for m in periodic:
        slot = 2 * (m.born // CYCLE) + ((m.ue % 6) // 3)
        period_arrivals.append((ready_at_slot(slot), m))
    bound = capacity_bound(events, lanes)
    perfect = capacity_bound(events, lanes, own_request=False)
    alone_late = sum(not capacity_bound([m], lanes) for m in events)
    results = {}
    for name in ("oldest", "newest", "last_service"):
        allocated, empty, positive_sr, cross_packet, sr_run = run_rule(events, lanes, name)
        arrivals = period_arrivals + [(ready_at_slot(s), m) for m, s in allocated.items()]
        done = class_forward(arrivals)
        ungated = class_forward(arrivals, False)
        timely = {m for m in events if done.get(m, float("inf")) <= m.due * 1000}
        p_ok = sum(done[m] <= m.due * 1000 for m in periodic)
        changed = sum((done.get(m, float("inf")) <= m.due * 1000)
                      != (ungated.get(m, float("inf")) <= m.due * 1000)
                      for m in periodic + events)
        results[name] = timely
        if name == "oldest":
            oldest_done, oldest_open, oldest_slots = done, ungated, allocated
            oldest_positive, oldest_cross, oldest_run = positive_sr, cross_packet, sr_run
            summary = [profile, seed, mcs, len(periodic), len(events), lanes, alone_late,
                       len(bound), len(timely), p_ok, changed, len(allocated) + empty, empty]
        elif name == "newest":
            newest_done = done
        else:
            history_done = done
            history_cost = (len(allocated) + empty, empty, positive_sr)
    # The relaxed timetable is also checked with all frames actually serialized.
    bound_done = class_forward(period_arrivals + [(ready_at_slot(s), m) for m, s in bound.items()])
    bound_witness = {m for m in bound if bound_done[m] <= m.due * 1000}
    witness, wasted, witness_sr, _, _ = run_rule(events, lanes, plan=bound)
    assert witness == bound and wasted == 0
    # With 100% delivery an older packet cannot supply the SR for a successor
    # that was unborn at the snapshot. The old packet was still waiting then.
    # Sending for that UE suppresses its SR; until the next batch it cannot send
    # again, and the new batch has at most one grant/UE and one packet/grant.
    # By the successor's release the older packet has already expired.
    full_upper = len(perfect)
    if len(bound) < len(events):
        full_upper = min(full_upper, len(events) - 1)
    assert len(bound_witness) <= full_upper and all(len(v) <= full_upper for v in results.values())
    if stream:
        for m in sorted(periodic + events):
            stream.writerow([profile, seed, mcs, m.ue, m.seq, m.born, m.due,
                             "" if m.periodic else (first_request(m) * CYCLE + 4500),
                             oldest_slots.get(m, ""), oldest_done.get(m, ""),
                             oldest_open.get(m, ""), newest_done.get(m, ""), history_done.get(m, ""),
                             bound.get(m, ""), bound_done.get(m, "")])
    return summary + [len(results["newest"]), len(results["oldest"] - results["newest"]),
                      len(results["newest"] - results["oldest"]), len(bound_witness),
                      len(bound_witness - results["oldest"]), len(results["oldest"] - bound_witness),
                      len(perfect), oldest_positive, witness_sr, oldest_cross, oldest_run,
                      len(results["last_service"]), len(results["last_service"] - results["oldest"]),
                      len(results["oldest"] - results["last_service"]), *history_cost, full_upper]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=Path, help="optional per-message CSV for all schedules")
    args = parser.parse_args()
    outf = args.messages.open("w", newline="", encoding="utf-8") if args.messages else None
    stream = csv.writer(outf) if outf else None
    try:
        if stream:
            stream.writerow(["profile", "seed", "mcs", "ue", "sequence", "born_us",
                             "deadline_us", "first_possible_sr_snapshot_us", "oldest_event_ul_slot",
                             "oldest_finish_ns", "oldest_open_finish_ns", "newest_finish_ns", "history_finish_ns",
                             "offline_event_ul_slot", "offline_finish_ns"])
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["profile", "seed", "mcs", "status", "events", "events_per_slot",
                         "no_solo_position", "own_sr_upper", "oldest_ok", "status_ok", "gate_flips",
                         "oldest_grants", "oldest_empty", "newest_ok", "oldest_only",
                         "newest_only", "offline_serialized_ok", "offline_only", "oldest_only_vs_offline",
                         "relaxed_upper", "oldest_positive_sr", "offline_positive_sr",
                         "oldest_cross_packet", "oldest_max_consecutive_positive_sr", "history_ok",
                         "history_only", "oldest_only_vs_history", "history_grants", "history_empty",
                         "history_positive_sr", "online_calendar_upper"])
        for profile in ("slow", "control"):
            for seed in (0, 1):
                for mcs in (7, 4, 9):
                    writer.writerow(assess(profile, seed, mcs, stream))
    finally:
        if outf:
            outf.close()


if __name__ == "__main__":
    main()
