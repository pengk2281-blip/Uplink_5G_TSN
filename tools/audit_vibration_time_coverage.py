"""Count source-side deadline overlaps on the frozen workcell clock. No scheduler is run."""

import csv
import gzip
import hashlib
import json
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
SOURCE = ROOT / "vehicle_workcell_infeed_overlap_v1" / "inputs"
OUT = ROOT / "vibration_time_coverage_v1"
MS = 1_000_000
SECOND = 1000 * MS
STEP = 5 * MS
NORMAL = 500 * MS
SPLIT = 1200 * SECOND
STAT_PERIOD = 60 * SECOND
WAVE_TTL = 100 * MS
STAT_TTL = 500 * MS
SHORT_TTL = 50 * MS
MONITORS = {0, 1}
PERIODIC = {"PressStatistics", "AGVStatusReport"}
DOUBLE = {"FeedRequest", "PressState"}
LAYOUT = struct.Struct("<qqI")
PHASES = ("both", "wave_only", "stat_only", "neither")


@dataclass(frozen=True)
class Event:
    gateway: int
    kind: str
    copies: tuple

    @property
    def ready(self):
        return self.copies[-1][0]

    @property
    def due(self):
        return self.copies[0][0] + SHORT_TTL


def read_events(meta):
    flows = meta["flows"]
    arrivals = [[] for _ in flows]
    counts = Counter()
    stats = defaultdict(set)
    source_hash = hashlib.sha256()
    with (SOURCE / "source.bin").open("rb") as src:
        while chunk := src.read(LAYOUT.size * 65536):
            source_hash.update(chunk)
            for msg, born, flow_id in LAYOUT.iter_unpack(chunk):
                counts[flow_id] += 1
                flow = flows[flow_id]
                if flow["kind"] == "PressStatistics":
                    stats[born].add(flow["gateway"])
                elif flow["kind"] not in PERIODIC:
                    arrivals[flow_id].append((born, msg))
    assert source_hash.hexdigest() == meta["binary_sha256"]
    assert all(counts[i] == f["source_count"] for i, f in enumerate(flows))
    assert sorted(stats) == list(range(0, meta["final_original_time_ns"] + 1, STAT_PERIOD))
    assert all(stations == set(range(9)) for stations in stats.values())
    grouped = defaultdict(list)
    for i, flow in enumerate(flows):
        if flow["kind"] not in PERIODIC:
            assert flow["deadline_ns"] == SHORT_TTL
            grouped[flow["gateway"], flow["kind"]].append(arrivals[i])
    events = []
    max_skew = 0
    for (gw, kind), streams in grouped.items():
        assert len(streams) == (2 if kind in DOUBLE else 1)
        last_due = -1
        for values in zip(*streams, strict=True):
            copies = tuple(sorted(values))
            event = Event(gw, kind, copies)
            assert last_due < copies[0][0] and event.ready < event.due
            last_due = event.due
            max_skew = max(max_skew, event.ready - copies[0][0])
            events.append(event)
    return sorted(events, key=lambda e: e.ready), max_skew


def phase(t):
    wave = t % SECOND < WAVE_TTL
    stat = t % STAT_PERIOD < STAT_TTL
    if wave and stat:
        return "both"
    if wave:
        return "wave_only"
    return "stat_only" if stat else "neither"


def write_csv(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def event_detail(event, cut):
    return dict(gateway=event.gateway, kind=event.kind, ids=[r[1] for r in event.copies],
                born_ns=[r[0] for r in event.copies], earliest_due_ns=event.due,
                left_ms=(event.due - cut) / MS,
                max_extra_batches_if_unsent=(event.due - cut - STEP - 1) // STEP)


def continuous_peak(intervals):
    # Combine the marks at each timestamp so touching right-open intervals never overlap.
    changes = defaultdict(Counter)
    for lo, hi, gw in intervals:
        changes[lo][gw] += 1
        changes[hi][gw] -= 1
    active = Counter()
    peak = 0
    for delta in (changes[t] for t in sorted(changes)):
        active.update(delta)
        peak = max(peak, sum(v > 0 for v in active.values()))
    return peak


def census(name, start, end, indexed, events):
    bin_counts = defaultdict(Counter)
    episode_counts = Counter()
    birth_counts = Counter()
    at_joint = defaultdict(Counter)
    event_counts = Counter(e.kind for e in events if start <= e.copies[0][0] < end)
    # Continuous intersection vs a usable 5-ms clock point. Count each common window once.
    continuous = defaultdict(list)
    births = defaultdict(set)
    for e in events:
        if start <= e.ready < end:
            births[e.ready // STEP].add(e.gateway)
        if e.due <= start or e.ready >= end:
            continue
        for cycle in (e.ready // STAT_PERIOD, e.ready // STAT_PERIOD + 1):
            release = cycle * STAT_PERIOD
            lo, hi = max(start, release, e.ready), min(end, release + WAVE_TTL, e.due)
            if lo < hi:
                continuous[release].append((lo, hi, e.gateway))
    birth_counts.update(phase(bucket * STEP) for bucket, senders in births.items() if len(senders) >= 2)
    rows = []
    joint_cuts = []
    last_cut, last_phase = -2 * STEP, None
    for cut in sorted(indexed):
        if not start <= cut < end:
            continue
        entries = indexed[cut]
        group = {e.gateway for e in entries}
        p = phase(cut)
        n = len(group)
        bin_counts[p][n] += 1
        # This is the generation bucket itself, independent of when a request is published.
        same_bucket = {e.gateway for e in entries if (e.ready // STEP + 1) * STEP == cut}
        if p == "both":
            at_joint[cut // STAT_PERIOD][n] += 1
        if n < 2:
            continue
        first = cut != last_cut + STEP or last_phase != p
        if first:
            episode_counts[p] += 1
        last_cut, last_phase = cut, p
        row = dict(segment=name, phase=p, cut_s=cut / SECOND,
                   episode=episode_counts[p], gateways=n,
                   new_in_previous_5ms=len(same_bucket),
                   other_wave_gateways=" ".join(map(str, sorted(MONITORS - group))) if p in ("both", "wave_only") else "",
                   other_stat_gateways=" ".join(map(str, sorted(set(range(9)) - group))) if p in ("both", "stat_only") else "",
                   wave_left_ms=(WAVE_TTL - cut % SECOND) / MS if p in ("both", "wave_only") else "",
                   stat_left_ms=(STAT_TTL - cut % STAT_PERIOD) / MS if p in ("both", "stat_only") else "",
                   short_events=json.dumps([event_detail(e, cut) for e in entries], separators=(",", ":")))
        rows.append(row)
        if p == "both":
            joint_cuts.append(row)
    # The service phases repeat every 60 seconds. Include empty cuts in every denominator.
    denom = Counter()
    for offset in range(0, STAT_PERIOD, STEP):
        first = offset + max(0, (start - offset + STAT_PERIOD - 1) // STAT_PERIOD) * STAT_PERIOD
        if first < end:
            denom[phase(offset)] += 1 + (end - 1 - first) // STAT_PERIOD
    bins = []
    for p in PHASES:
        counts = bin_counts[p]
        bins.append(dict(segment=name, phase=p, all_cuts=denom[p],
                         zero=denom[p] - sum(counts.values()), one=counts[1], two=counts[2],
                         three_or_more=sum(v for k, v in counts.items() if k >= 3),
                         max_gateways=max(counts, default=0), multi_episodes=episode_counts[p],
                         multi_birth_buckets=birth_counts[p]))
    releases = range(((start + STAT_PERIOD - 1) // STAT_PERIOD) * STAT_PERIOD, end, STAT_PERIOD)
    waves = Counter(max(c, default=0) for c in at_joint.values())
    windows = []
    for t in releases:
        cuts = at_joint[t // STAT_PERIOD]
        windows.append(dict(segment=name, cycle_s=t // SECOND, continuous_any=int(t in continuous),
                            continuous_peak=continuous_peak(continuous.get(t, ())),
                            single_cuts=cuts[1], multi_cuts=sum(v for k, v in cuts.items() if k >= 2),
                            peak_gateways=max(cuts, default=0)))
    return (dict(segment=name, start_ns=start, end_exclusive_ns=end, short_operations=event_counts,
                 joint_windows=len(releases), continuous_any_windows=len(continuous),
                 continuous_multi_windows=sum(w["continuous_peak"] >= 2 for w in windows),
                 joint_windows_with_cut=sum(waves.values()), joint_windows_with_multiple=sum(v for k, v in waves.items() if k >= 2)),
            bins, windows, rows, joint_cuts)


def main():
    meta = json.loads((SOURCE / "source_meta.json").read_text(encoding="utf-8"))
    events, skew = read_events(meta)
    end = meta["final_original_time_ns"] + 1
    indexed = defaultdict(list)
    for event in events:
        for cut in range((event.ready // STEP + 1) * STEP, min(end, event.due), STEP):
            indexed[cut].append(event)
    segments = [census(name, a, b, indexed, events) for name, a, b in
                (("startup", 0, NORMAL), ("first20", NORMAL, SPLIT), ("rest", SPLIT, end))]
    OUT.mkdir(exist_ok=True)
    summary = dict(source_sha256=meta["binary_sha256"], copy_max_skew_ns=skew, segments=[s[0] for s in segments])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for i, file in enumerate(("cut_counts.csv", "joint_windows.csv", "all_multi_cuts.csv.gz", "joint_multi_cuts.csv"), 1):
        write_csv(OUT / file, [row for s in segments for row in s[i]])


if __name__ == "__main__":
    main()
