"""Compare the shared causal prefix of the five-encounter and frozen packing calendars."""

import argparse
import csv
import gzip
import hashlib
import heapq
import json
import struct
from itertools import zip_longest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "r20_6g_tsn" / "artifacts"
FROZEN = ARTIFACTS / "vibration_packing_v1"
NEW = ARTIFACTS / "vibration_five_windows_v1"
SOURCE = ARTIFACTS / "vehicle_workcell_infeed_overlap_v1" / "inputs"
RADIO = ROOT / "tmp" / "vehicle_workcell_service_history_v1"
SECOND = 1_000_000_000
BOUNDARY = 1_200 * SECOND
RECORD = struct.Struct("<qqI")
SEEDS = (1811, 1812)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ordinary_prefix(path):
    with path.open("rb") as stream:
        while block := stream.read(RECORD.size * 65536):
            for message, born, flow in RECORD.iter_unpack(block):
                if born >= BOUNDARY:
                    return
                yield born, message, flow


def check_inputs():
    archived = read_json(FROZEN / "inputs.json")
    replay = read_json(NEW / "inputs.json")
    source = SOURCE / "source.bin"
    base_sha = digest(source)
    if base_sha != archived["source_sha256"] or base_sha != replay["source_sha256"]:
        raise ValueError("Long run and frozen packing executor used different base arrivals")
    if replay["source_end_ns"] <= (44340 * SECOND + SECOND // 2):
        raise ValueError("Input ends before the final encounter's original monitoring contracts expire")
    wave = [(second * SECOND, 100_000_000 + 2 * second + gateway, 48 + gateway)
            for second in range(BOUNDARY // SECOND) for gateway in (0, 1)]
    updated = hashlib.sha256()
    births = 0
    for born, message, flow in heapq.merge(ordinary_prefix(source), wave):
        updated.update(RECORD.pack(message, born, flow))
        births += 1
    mixed_sha = updated.hexdigest()
    if mixed_sha != archived["mixed_input_sha256"] or mixed_sha != replay["mixed_prefix_sha256"]:
        raise ValueError("Long run differs from the archived mixed source before 1200 seconds")
    radio_hashes = {}
    for seed in SEEDS:
        key = str(seed)
        radio_hashes[key] = digest(RADIO / f"{seed}.bin")
        if not (radio_hashes[key] == archived["radio_sha256"][key] == replay["radio_sha256"][key]):
            raise ValueError(f"Full-length radio trace differs for seed {seed}")
    return dict(source_sha256=base_sha, mixed_prefix_sha256=mixed_sha,
                prefix_births=births, radio_sha256=radio_hashes)


def rows_before(path, kind):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if kind == "receipts":
                # The reference stops generating at 1200 s and then drains;
                # either later endpoint could depend on the long run's new traffic.
                if max(int(row["end_ns"]), int(row["open_end_ns"])) < BOUNDARY:
                    yield row
            elif int(row["cut_ns"]) < BOUNDARY:
                yield row


def keyed_receipts(path):
    result = {}
    for row in rows_before(path, "receipts"):
        message = int(row["id"])
        if message in result:
            raise ValueError(f"{path}: duplicate receipt for {message}")
        result[message] = row
    return result


def compare_seed(seed):
    before = FROZEN / str(seed) / "new_calendar"
    actual = NEW / str(seed)
    matched = {}
    for name in ("grants", "decisions", "receipts"):
        file = f"{name}.csv.gz"
        reference = before / file
        if digest(reference) != read_json(before / "manifest.json")["artifact_sha256"][file]:
            raise ValueError(f"Archived {seed}/{file} hash changed")
        if name == "receipts":
            old, new = keyed_receipts(reference), keyed_receipts(actual / file)
            if old.keys() != new.keys():
                raise ValueError(f"{seed}: prefix receipt IDs differ: {sorted(old.keys() ^ new.keys())[:8]}")
            for message, row in old.items():
                if row != new[message]:
                    raise ValueError(f"{seed}: receipt {message} differs: {row} vs {new[message]}")
            matched[name] = len(old)
        else:
            pairs = zip_longest(rows_before(reference, name), rows_before(actual / file, name))
            matched[name] = 0
            for number, (expected, observed) in enumerate(pairs, 1):
                if expected != observed:
                    raise ValueError(f"{seed} {name} row {number} differs: {expected} vs {observed}")
                matched[name] = number
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    info = check_inputs()
    if not args.inputs_only:
        info["cut_before_ns"] = BOUNDARY
        info["endpoint_filter"] = "Both gated and open endpoint completions strictly before boundary"
        info["matched_full_rows"] = {str(seed): compare_seed(seed) for seed in SEEDS}
        (NEW / "prefix_validation.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
