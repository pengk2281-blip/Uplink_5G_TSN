"""Immutable standard-sourced configurations for heterogeneous 6G-TSN mixed uplink.

Provenance summary (answering THESIS_GOALS.md §2 Three Questions):
1. Radio frame & bandwidth: Rel-20 TR 38.760-1 / Rel-19 TS 38.211 & 38.214 (4 GHz InF,
   30 kHz SCS, 51 PRB / 20 MHz, 5 ms TDD period DDDDDDDSUU with U0=+4.0ms, U1=+4.5ms,
   16 CCE control budget = max 4 dynamic grants per 5 ms batch, up to 2 FDMA grants/slot).
2. Correlated wireless channel & HARQ: 3GPP TR 38.901 InF-DH NLOS path loss + Gauss-Markov
   temporal correlation + TS 38.321 HARQ Chase combining with 1-batch causal feedback delay.
3. Heterogeneous mixed flows: 3GPP TS 22.104 V19.2.0 / IIC Table 4 & 6 / Becker et al. 2026:
   - Class 1 (motion_plc): 4 UEs, 20 ms period, 100 B app (128 B IP), 15 ms deadline, SLA >= 99%
   - Class 2 (vision_sensor): 4 UEs, 25 ms period, 900 B app (928 B IP, multi-grant fragmented),
     25 ms deadline, per-flow SLA >= 90%
   - Class 3 (async_alarm): 8 UEs, stochastic arrivals (mean 32 ms), 220/420 B app,
     15/20 ms deadline, maximize end-to-end timely delivery & worst-UE fairness.
4. TSN cyclic TAS/CQF egress: IEC/IEEE 60802 100 Mbit/s shared industrial Ethernet trunk
   with 5 ms cycle and dedicated wireless TAS slice [+0.15 ms, +0.55 ms) (400 us = 5,000 B
   wire capacity/cycle), creating genuine U0 (catches current gate) vs U1 (waits next cycle)
   cross-domain coupling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Tuple


MS = 1_000_000
US = 1_000
PERIOD_NS = 5 * MS
SLOT_NS = 500 * US
DECISION_OFFSET_NS = 500 * US  # Slot 0 PDCCH preparation cut (+0.5 ms into 5 ms DDDDDDDSUU period)
SLOT_OFFSETS_NS = (4_000 * US, 4_500 * US)  # U0 = +4.0 ms, U1 = +4.5 ms
DECODE_FORWARD_NS = 500 * US  # air decode + local bridge enqueue
UDP_IPV4_BYTES = 28
TB_HEAD_BYTES = 16
MTU_PAYLOAD_BYTES = 1472


@dataclass(frozen=True)
class TrafficClassSpec:
    name: str
    ue_ids: Tuple[int, ...]
    is_periodic: bool
    period_ns: int  # mean inter-arrival if stochastic
    payload_choices_B: Tuple[int, ...]
    deadline_choices_ns: Tuple[int, ...]
    sla_target_timely: float  # e.g. 0.98 for motion_plc, 0.90 for vision_sensor, 0.0 for async max
    is_protected_sla: bool
    # Aperiodic arrival model (defaults reproduce the v1-v3 shifted-exponential generator exactly)
    arrival: str = "shifted_exp"  # "shifted_exp" | "uniform"
    min_gap_ns: int = 5 * MS
    max_gap_ns: int = 0  # only used when arrival == "uniform"


DEFAULT_CLASSES: Tuple[TrafficClassSpec, ...] = (
    TrafficClassSpec(
        name="motion_plc",
        ue_ids=(0, 1, 2, 3),
        is_periodic=True,
        period_ns=20 * MS,
        payload_choices_B=(100,),
        deadline_choices_ns=(15 * MS,),
        sla_target_timely=0.98,
        is_protected_sla=True,
    ),
    TrafficClassSpec(
        name="vision_sensor",
        ue_ids=(4, 5, 6, 7),
        is_periodic=True,
        period_ns=25 * MS,
        payload_choices_B=(1100,),
        deadline_choices_ns=(25 * MS,),
        sla_target_timely=0.90,
        is_protected_sla=True,
    ),
    TrafficClassSpec(
        name="async_event",
        ue_ids=(8, 9, 10, 11, 12, 13, 14, 15),
        is_periodic=False,
        period_ns=38 * MS,
        payload_choices_B=(240, 480),
        deadline_choices_ns=(15 * MS, 20 * MS),
        sla_target_timely=0.0,
        is_protected_sla=False,
    ),
)


# v4 standard-grounded configuration (frozen before any v4 scheduler/RL runs):
# - motion_plc: IIC Table 4 (50-1000 B, 2-20 ms, latency < 90% period) -> 4 UEs, 20 ms, 100 B, 15 ms, SLA >= 98%
# - vision_sensor: IIC Table 4 upper payload (1000 B), 25 fps industrial inspection (40 ms), 30 ms deadline, SLA >= 90%
# - async_event: IIC Table 6 / Becker et al. 2026 Table I (uniform 20-50 ms, mean 35 ms), (200, 400) B, (15, 20) ms
V4_CLASSES: Tuple[TrafficClassSpec, ...] = (
    TrafficClassSpec(
        name="motion_plc",
        ue_ids=(0, 1, 2, 3),
        is_periodic=True,
        period_ns=20 * MS,
        payload_choices_B=(100,),
        deadline_choices_ns=(15 * MS,),
        sla_target_timely=0.98,
        is_protected_sla=True,
    ),
    TrafficClassSpec(
        name="vision_sensor",
        ue_ids=(4, 5, 6, 7),
        is_periodic=True,
        period_ns=40 * MS,
        payload_choices_B=(1000,),
        deadline_choices_ns=(30 * MS,),
        sla_target_timely=0.90,
        is_protected_sla=True,
    ),
    TrafficClassSpec(
        name="async_event",
        ue_ids=(8, 9, 10, 11, 12, 13, 14, 15),
        is_periodic=False,
        period_ns=35 * MS,  # mean of uniform(20 ms, 50 ms)
        payload_choices_B=(200, 400),
        deadline_choices_ns=(15 * MS, 20 * MS),
        sla_target_timely=0.0,
        is_protected_sla=False,
        arrival="uniform",
        min_gap_ns=20 * MS,
        max_gap_ns=50 * MS,
    ),
)


def make_v4_cell_config(episode_duration_ns: int = 5_000 * MS) -> "CellConfig":
    """Return the immutable v4 standard-grounded CellConfig (does not alter v1-v3 defaults)."""
    return CellConfig(
        episode_duration_ns=episode_duration_ns,
        drain_duration_ns=100 * MS,
        classes=V4_CLASSES,
        channel=InFChannelConfig(),
        tsn=TSNGateConfig(),
        drop_expired_at_ue=True,
    )


@dataclass(frozen=True)
class InFChannelConfig:
    """3GPP TR 38.901 InF correlated fading + TS 38.214 MCS + TS 38.321 HARQ."""

    prbs_per_slot: int = 51
    max_grants_per_slot: int = 2
    max_grants_per_batch: int = 4  # 16 CCE / 4 CCE per DCI
    min_mcs: int = 5
    max_mcs: int = 16
    temporal_rho: float = 0.85  # 25–30 ms coherence time over 5 ms batches
    bler_init: float = 0.10
    bler_retx_factor: float = 0.25
    feedback_delay_ns: int = DECODE_FORWARD_NS


@dataclass(frozen=True)
class TSNGateConfig:
    """IEEE 802.1Qbv cyclic TAS egress port on 100 Mbit/s industrial Ethernet."""

    cycle_ns: int = PERIOD_NS
    bps: int = 100_000_000  # 100 Mbit/s IEC/IEEE 60802 industrial Ethernet cell port
    # Dedicated wireless TAS slice [+0.10 ms, +0.42 ms): U0 (+0.00 ms) catches current gate;
    # U1 (+0.50 ms) misses +0.42 ms close and waits +4.60 ms for next cycle's gate.
    window_open_offset_ns: int = 100 * US
    window_duration_ns: int = 320 * US  # 320 us @ 100 Mbps = 4,000 wire bytes per 5 ms cycle


@dataclass(frozen=True)
class SeedSplitConfig:
    """Strict namespace & index isolation across Train / Dev / Blind-Cert."""

    train_episodes: Tuple[int, int] = (0, 1000)
    dev_episodes: Tuple[int, int] = (1000, 2000)
    cert_episodes: Tuple[int, int] = (2000, 3000)

    def verify_access(self, split: str, episode_id: int, allow_cert: bool = False) -> None:
        if split == "train":
            lo, hi = self.train_episodes
        elif split == "dev":
            lo, hi = self.dev_episodes
        elif split == "cert":
            if not allow_cert:
                raise PermissionError(
                    f"Blind confirmation split 'cert' (episode {episode_id}) is locked before Stage E4!"
                )
            lo, hi = self.cert_episodes
        else:
            raise ValueError(f"unknown split {split!r}")
        if not lo <= episode_id < hi:
            raise ValueError(f"episode_id {episode_id} outside {split} range [{lo}, {hi})")


@dataclass(frozen=True)
class CellConfig:
    """Complete immutable configuration for one 6G-TSN mixed-uplink cell scenario."""

    episode_duration_ns: int = 5_000 * MS  # 1,000 TDD batches per episode
    drain_duration_ns: int = 100 * MS
    classes: Tuple[TrafficClassSpec, ...] = DEFAULT_CLASSES
    channel: InFChannelConfig = InFChannelConfig()
    tsn: TSNGateConfig = TSNGateConfig()
    drop_expired_at_ue: bool = True

    @property
    def num_ues(self) -> int:
        return sum(len(c.ue_ids) for c in self.classes)

    @property
    def source_batches(self) -> int:
        return self.episode_duration_ns // PERIOD_NS

    @property
    def total_batches(self) -> int:
        return (self.episode_duration_ns + self.drain_duration_ns) // PERIOD_NS

    def class_of_ue(self, ue: int) -> TrafficClassSpec:
        for spec in self.classes:
            if ue in spec.ue_ids:
                return spec
        raise KeyError(f"unknown ue={ue}")

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
