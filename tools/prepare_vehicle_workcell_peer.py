"""Combine the two archived same-clock UWiCORE extracts without sampling new traffic."""
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from tools import prepare_workcell_gateways as source
from tools import replay_workcell_gateways as radio


VEHICLE_INPUTS = source.OUT.parent / "workcell_residual_v1_20261115" / "inputs"
VEHICLE_OFFSET = radio.GATEWAYS
VEHICLE_PERIOD = 100 * radio.MS
VEHICLE_TYPES = {"AGVStatusReport", "TransportCompleted", "ACK"}


@dataclass(frozen=True)
class PeerRecord(radio.Record):
    kind: str = ""


@lru_cache(maxsize=1)
def vehicle_contracts():
    """Recover the destination and contract omitted from the compact offered-byte log."""
    flow_rows = json.loads((source.FROZEN / "flows.json").read_text(encoding="utf-8"))
    contracts = json.loads((source.FROZEN / "contracts.json").read_text(encoding="utf-8"))
    by_sender_kind = {}
    for row in flow_rows:
        sender, kind = row["tx"], row["message_type"]
        if sender not in {f"AGV #{i}" for i in range(1, 6)}:
            continue
        if kind not in VEHICLE_TYPES or len(row["contracts"]) != 1 or (sender, kind) in by_sender_kind:
            raise ValueError(f"ambiguous archived AGV flow {row}")
        contract = contracts[row["contracts"][0]]
        assert contract["message_type"] == kind
        by_sender_kind[sender, kind] = (row["rx"], contract["size_raw"],
                                        int(contract["deadline_ms"] * radio.MS))
    if len(by_sender_kind) != 5 * len(VEHICLE_TYPES):
        raise ValueError("expected all five vehicles and their three recorded flow types")
    return by_sender_kind


@lru_cache(maxsize=2)
def vehicle_input(label):
    meta = json.loads((VEHICLE_INPUTS / f"agv_{label}.json").read_text(encoding="utf-8"))
    path = VEHICLE_INPUTS / f"agv_{label}_offered.csv.gz"
    assert meta["original_start_s"] == source.STARTS[label] and meta["zip_SHA256"] == source.ZIP_SHA
    assert source.sha256(path) == meta["inputs_SHA256"]
    contracts = vehicle_contracts()
    observed_phases = defaultdict(set)
    records = []
    # No earlier batch can serve a new arrival after its final position started.
    previous_last_start = radio.POSITION_OFFSETS[-1] - radio.PERIOD
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            born = int(row["when"])
            local_gw = int(row["gw"])
            kind = row["kind"]
            sender = f"AGV #{local_gw + 1}"
            destination, size, duration = contracts[sender, kind]
            assert size + radio.mira.UDP_IPV4 == int(row["ip"])
            if born < 0 and kind == "AGVStatusReport":
                # Signed residual from the nearest nominal tick using only pre-window data.
                phase = (born + VEHICLE_PERIOD // 2) % VEHICLE_PERIOD - VEHICLE_PERIOD // 2
                observed_phases[local_gw].add(phase)
            if not previous_last_start < born < radio.SOURCE_END:
                continue
            flow = radio.mira.MONITOR if kind == "AGVStatusReport" else radio.mira.HEAT
            records.append(PeerRecord(flow, int(row["number"]), born, size, VEHICLE_OFFSET + local_gw,
                                      born + duration, sender, destination, kind))
    phases = set.union(*observed_phases.values())
    if len(observed_phases) != 5 or len(phases) != 1:
        raise ValueError("the pre-window observations do not establish a common vehicle phase")
    carried_bytes = sum(m.radio_bytes for m in records if m.born < 0)
    assert carried_bytes == meta["costs_including_drain"]["initial_unsent_ip_B"]
    assert Counter(m.kind for m in records if m.born >= 0) == meta["record_types"]
    return tuple(records), phases.pop()


def load_phase(label):
    """Signed vehicle phase estimated solely from the earlier 2 s of source records."""
    return vehicle_input(label)[1]


def load_source(label):
    """Preserve original Iteration IDs; rows born before zero only supply boundary load."""
    summary = json.loads((source.OUT / "source_summary.json").read_text(encoding="utf-8"))
    meta = summary["inputs"][label]
    path = source.OUT / f"source_{label}.csv"
    assert meta["original_start_s"] == source.STARTS[label] and source.sha256(path) == meta["sha256"]
    records = []
    for row in radio.read_source(path):
        kind = "PressState" if row.traffic_class == "async" else "PressStatistics"
        records.append(PeerRecord(row.flow, row.seq, row.born, row.size, row.gateway, row.deadline,
                                  row.origin, row.destination, kind))
    assert Counter(r.traffic_class for r in records) == meta["messages"]
    records.extend(vehicle_input(label)[0])
    assert len({r.seq for r in records}) == len(records)
    return sorted(records, key=lambda r: (r.born, r.seq))


if __name__ == "__main__":
    for segment in source.STARTS:
        data = load_source(segment)
        print(json.dumps({"segment": segment, "vehicle_phase_ns": load_phase(segment),
                          "measured_by_kind": dict(Counter(m.kind for m in data if m.born >= 0)),
                          "carried_ids": [m.key for m in data if m.born < 0]}))
