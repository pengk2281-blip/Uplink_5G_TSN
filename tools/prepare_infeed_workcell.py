"""Extract recorded feed requests from the three press-line infeed devices."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from decimal import Decimal
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

from tools import prepare_vehicle_workcell_peer as peer
from tools import prepare_workcell_gateways as frozen
from tools import replay_workcell_gateways as radio


ROOT = frozen.OUT.parent / "vehicle_workcell_infeed_v1"
SENDERS = {f"InToConveyor #{i}": i + 13 for i in range(1, 4)}
DURATION = 50 * radio.MS
FIELDS = ("Iteration", "Timestamp", "Transmitter", "Receiver", "Message Type", "Communication Type",
          "Period", "Data Size", "Latency", "Reliability", "Confirmation")


def paired_summary(rows):
    """Check whether two destination reports have unique overlapping delivery windows.

    No common workpiece identifier appears in the source; pairing is an audit
    of recorded timestamps and destinations only and never alters source IDs.
    """
    arms = [sorted((born, number) for born, number, arm in rows if arm == k) for k in (1, 2)]
    stamps = [[t for t, _ in group] for group in arms]
    neighbors = []
    for k, group in enumerate(arms):
        other = stamps[1-k]
        neighbors.append([(bisect_right(other, born - DURATION), bisect_left(other, born + DURATION))
                          for born, _ in group])
    deltas = Counter()
    paired = [set(), set()]
    for i, (first, after) in enumerate(neighbors[0]):
        if after == first + 1 and neighbors[1][first] == (i, i + 1):
            deltas[arms[1][first][0] - arms[0][i][0]] += 1
            paired[0].add(i)
            paired[1].add(first)
    unmatched = [[num for i, (_, num) in enumerate(group) if i not in paired[k]] for k, group in enumerate(arms)]
    return dict(arm1_messages=len(arms[0]), arm2_messages=len(arms[1]), unique_window_pairs=sum(deltas.values()),
                same_ns_pairs=deltas[0], unequal_ns_pairs=sum(deltas.values()) - deltas[0],
                max_abs_offset_ns=max(map(abs, deltas), default=None),
                arm2_minus_arm1_ns={str(k): n for k, n in sorted(deltas.items())},
                unpaired_or_ambiguous_ids_by_arm=unmatched)


def write_records(path, values):
    with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as z:
        with io.TextIOWrapper(z, encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(values)
    return frozen.sha256(path)


def extract(root):
    archive = frozen.FROZEN / "Smart-Manufacturing-Dataset.zip"
    if frozen.sha256(archive) != frozen.ZIP_SHA:
        raise ValueError("UWiCORE ZIP differs from the frozen source")
    flows = json.loads((frozen.FROZEN / "flows.json").read_text(encoding="utf-8"))
    expected = {(r["tx"], r["rx"], r["message_type"]): r["count"] for r in flows if r["tx"] in SENDERS}
    counts = Counter()
    requests, received_acks = [], Counter()
    line_rows = {sender: [] for sender in SENDERS}
    with ZipFile(archive) as z, z.open(frozen.MEMBER) as f:
        header = next(csv.reader([next(f).decode("utf-8-sig")]))
        assert tuple(header) == FIELDS
        for total_rows, raw in enumerate(f, 1):
            if b"InToConveyor #" not in raw:
                continue
            row = next(csv.reader([raw.decode("utf-8")]))
            number, tx, rx, kind = int(row[0]), *row[2:5]
            if tx not in SENDERS:
                if rx in SENDERS and kind == "ACK":
                    received_acks[rx] += 1
                continue
            counts[tx, rx, kind] += 1
            line = SENDERS[tx] - 13
            arms = {f"RobotController {i} #{line}": i for i in (1, 2)}
            assert rx in arms and kind == "FeedRequest"
            assert (row[5], *map(Decimal, row[6:10]), row[10].lower()) == (
                "a", -1, 40, 50, Decimal("99.9999"), "true")
            born = frozen.ns(row[1])
            requests.append((born, row))
            line_rows[tx].append((born, number, arms[rx]))
    assert total_rows == 12_757_920 and counts == expected
    assert all(x[0] <= y[0] for x, y in zip(requests, requests[1:]))
    assert len({r[0] for _, r in requests}) == len(requests)
    out = root / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(archive_SHA256=frozen.ZIP_SHA, member=frozen.MEMBER, full_source_rows=total_rows,
                original_version="9298540c4879598f63c1f7163d7c9901cfb878a7",
                sender_gateway=SENDERS, message_type="FeedRequest", message_count=len(requests),
                contract=dict(mode="aperiodic", application_B=40, deadline_ms=50, period_field=-1,
                              reliability_percent=99.9999, confirmation_field=True),
                reverse_original_ACK_count=dict(received_acks),
                pair_rule="Mutual unique positive overlap of the two 50-ms contract windows within the same line",
                per_line={s: paired_summary(rs) for s, rs in line_rows.items()}, segments={})
    meta["full_records_SHA256"] = write_records(out / "all_feed_requests.csv.gz", (r for _, r in requests))
    for label, start in frozen.STARTS.items():
        origin = start * radio.SECOND
        end = origin + frozen.SPAN * radio.SECOND
        entries = [(t, r) for t, r in requests if origin <= t < end]
        timing, pair = {}, {}
        for tx in SENDERS:
            stamps = sorted((t, n) for t, n, _ in line_rows[tx])
            previous, following = max(x for x in stamps if x[0] < origin), min(x for x in stamps if x[0] >= end)
            timing[tx] = dict(last_before_id=previous[1], last_before_age_ns=origin - previous[0],
                              active_deadline_at_start_ids=[n for t, n in stamps if t < origin <= t + DURATION],
                              first_after_end_id=following[1], first_after_end_offset_ns=following[0]-end,
                              scored_deadlines_after_end_ids=[n for t, n in stamps if t < end < t + DURATION])
            pair[tx] = paired_summary([row for row in line_rows[tx] if origin <= row[0] < end])
        owners = Counter(r[2] for _, r in entries)
        sha = write_records(out / f"{label}.csv.gz", (r for _, r in entries))
        meta["segments"][label] = dict(original_start_s=start, duration_s=frozen.SPAN, count=len(entries),
                                      by_sender=owners, timing=timing, pairing=pair, source_SHA256=sha)
    with (out / "source_meta.json").open("x", encoding="utf-8") as file:
        json.dump(meta, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return meta


def load_extra(root, segment):
    folder = Path(root) / "inputs"
    meta = json.loads((folder / "source_meta.json").read_text(encoding="utf-8"))
    data = meta["segments"][segment]
    path = folder / f"{segment}.csv.gz"
    if meta["archive_SHA256"] != frozen.ZIP_SHA or frozen.sha256(path) != data["source_SHA256"]:
        raise ValueError("Input records do not match the archived source")
    if any(v["active_deadline_at_start_ids"] for v in data["timing"].values()):
        raise ValueError("An infeed source can carry a live request across the segment boundary")
    origin = data["original_start_s"] * radio.SECOND
    result = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            born = frozen.ns(row["Timestamp"]) - origin
            tx = row["Transmitter"]
            result.append(peer.PeerRecord(radio.mira.HEAT, int(row["Iteration"]), born, int(row["Data Size"]),
                                          SENDERS[tx], born + DURATION, tx, row["Receiver"], row["Message Type"]))
    assert len(result) == data["count"] and all(m.radio_bytes == 68 for m in result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    info = extract(args.out)
    print(info["message_count"], {s: v["count"] for s, v in info["segments"].items()})
