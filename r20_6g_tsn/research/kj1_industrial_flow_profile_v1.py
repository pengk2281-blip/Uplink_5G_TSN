"""Shared traffic identity and transport-block sizing for the industrial calendar."""

from dataclasses import dataclass
import hashlib

from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import (
    MCS_TABLE_1,
    calculate_tbs,
)

SOURCE_END = 1_000_000  # microseconds


@dataclass(frozen=True, order=True)
class Message:
    ue: int
    seq: int
    born: int

    @property
    def periodic(self):
        return self.ue < 12

    @property
    def due(self):
        return self.born + (8000 if self.periodic else 20000)


def source_value(profile, seed, ue, index):
    key = f"mixed-uplink-v1/{profile}/{seed}/{ue}/{index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def make_traffic(profile, seed):
    periodic = []
    events = []
    for ue in range(12):
        phase = 0 if ue < 6 else 5000
        for seq, born in enumerate(range(phase, SOURCE_END, 10000)):
            periodic.append(Message(ue, seq, born))
    low, high = (200000, 800000) if profile == "slow" else (20000, 50000)
    for ue in range(12, 24):
        seq = 0
        born = source_value(profile, seed, ue, seq) % ((low + high) // 2)
        while born < SOURCE_END:
            events.append(Message(ue, seq, born))
            seq += 1
            born += low + source_value(profile, seed, ue, seq) % (high - low + 1)
    return periodic, events


def minimum_prbs(mcs, payload):
    modulation, rate = MCS_TABLE_1[mcs]
    for width in range(1, 52):
        bits, _ = calculate_tbs(132 * width, modulation, rate)
        if bits >= (payload + 44) * 8:
            return width, bits // 8
    raise ValueError("Packet does not fit the carrier.")
