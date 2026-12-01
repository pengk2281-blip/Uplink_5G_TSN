"""Immutable experiment configurations, 3GPP TBS profiles, and provenance hashing."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import (
    MCS_TABLE_1,
    calculate_tbs,
)
from tools import check_mira_uplink_service as mira


MS = 1_000_000
SECOND = 1_000 * MS
PERIOD_NS = 5 * MS
SLOT_NS = 500_000
POSITION_OFFSETS_NS = (4_000_000, 4_500_000)
BASE_DECODE_DELAY_NS = 500_000  # physical air decode + gNB local egress forwarding
GATEWAYS = 9
PERIODIC_PERIOD_NS = 60 * SECOND
PERIODIC_TTL_NS = 500 * MS
PERIODIC_IP_BYTES = 101_904  # 100,000 B app + 68 * 28 B UDP/IPv4 headers
ASYNC_TTL_NS = 50 * MS
ASYNC_IP_BYTES = 1_028  # 1,000 B app + 28 B UDP/IPv4 header


@dataclass(frozen=True)
class RadioProfile:
    """3GPP TS 38.214 Table 5.1.3.1-1 single-layer CP-OFDM uplink capacity profile."""

    name: str
    prbs: int
    mcs: int
    provenance: str

    @property
    def tbs_bytes(self) -> int:
        return calculate_tbs(132 * self.prbs, *MCS_TABLE_1[self.mcs])[0] // 8

    @property
    def ip_capacity_bytes(self) -> int:
        cap = self.tbs_bytes - mira.TB_HEAD
        if cap <= 0:
            raise ValueError(f"non-positive net IP capacity for profile {self.name}")
        return cap

    def width_capacity_table(self) -> Tuple[int, ...]:
        """Return net IP capacity table indexed by PRB width 0..self.prbs."""
        table = [0]
        qm, r_code = MCS_TABLE_1[self.mcs]
        for w in range(1, self.prbs + 1):
            tbs = calculate_tbs(132 * w, qm, r_code)[0] // 8
            table.append(max(0, tbs - mira.TB_HEAD))
        return tuple(table)


# All profiles are computed directly from 3GPP TS 38.214 V19.2.0 MCS_TABLE_1 without interpolation.
PROFILES: Dict[str, RadioProfile] = {
    "native_51_7": RadioProfile(
        "native_51_7", 51, 7, "workcell_gateways_v1 native lower bound (848 B/slot)"
    ),
    "mid_106_18": RadioProfile(
        "mid_106_18", 106, 18, "3GPP TS 38.214 MCS18 boundary probe (4,721 B/slot)"
    ),
    "mid_106_20": RadioProfile(
        "mid_106_20", 106, 20, "3GPP TS 38.214 MCS20 intermediate contention (5,747 B/slot)"
    ),
    "mid_106_22": RadioProfile(
        "mid_106_22", 106, 22, "3GPP TS 38.214 MCS22 intermediate contention (6,771 B/slot)"
    ),
    "mid_106_24": RadioProfile(
        "mid_106_24", 106, 24, "3GPP TS 38.214 MCS24 upper-mid contention (7,925 B/slot)"
    ),
    "wide_106_28": RadioProfile(
        "wide_106_28", 106, 28, "workcell_gateways_v1 wide upper bound (9,721 B/slot)"
    ),
}


@dataclass(frozen=True)
class HarqConfig:
    """Wireless decoding error, HARQ combining gain, and control feedback timing."""

    bler_init: float = 0.0
    bler_retx_factor: float = 0.25  # Chase/IR combining reduction on retransmission
    feedback_ns: int = BASE_DECODE_DELAY_NS  # 500_000 (in-batch+1) or 5_500_000 (cross-2-batch)
    fading_mode: str = "fixed"  # "fixed" or "bosch_step"
    radio_seed: int = 20261124

    def __post_init__(self) -> None:
        if not 0.0 <= self.bler_init < 1.0:
            raise ValueError(f"invalid bler_init={self.bler_init}")
        if not 0.0 <= self.bler_retx_factor <= 1.0:
            raise ValueError(f"invalid bler_retx_factor={self.bler_retx_factor}")
        if self.feedback_ns < BASE_DECODE_DELAY_NS:
            raise ValueError("feedback_ns cannot be faster than physical decode delay")
        if self.fading_mode not in ("fixed", "bosch_step"):
            raise ValueError(f"unknown fading_mode={self.fading_mode}")


@dataclass(frozen=True)
class PeriodicContractConfig:
    """Mixed periodic protection contract (3A): mandatory line-heads + (m,k)-firm elastic presses."""

    mandatory_gateways: Tuple[int, ...] = (0, 3, 6)
    elastic_window_m: int = 5
    elastic_min_timely_k: int = 4
    first_wave_offset_ns: int = 1_000 * MS  # q1/q3 periodic waves begin at t = 1.0 s

    def __post_init__(self) -> None:
        if not 1 <= self.elastic_min_timely_k <= self.elastic_window_m:
            raise ValueError("invalid (m,k)-firm window parameters")

    def is_mandatory(self, gw: int) -> bool:
        return gw in self.mandatory_gateways


@dataclass(frozen=True)
class DataSplitConfig:
    """Physical time-range isolation of the 19h UWiCoRE source.

    q1 (17,099..17,699 s) lies strictly inside Train (0..36,000 s).
    q3 (51,359..51,959 s) lies strictly inside Dev (36,000..54,000 s).
    Cert (54,000..68,400 s) is blind-frozen and blocked from E1/E2 loaders.
    """

    train_range_s: Tuple[int, int] = (0, 36_000)
    dev_range_s: Tuple[int, int] = (36_000, 54_000)
    cert_range_s: Tuple[int, int] = (54_000, 68_400)

    def assert_not_cert(self, start_s: int, duration_s: int) -> None:
        end_s = start_s + duration_s
        c0, c1 = self.cert_range_s
        if not (end_s <= c0 or start_s >= c1):
            raise PermissionError(
                f"segment [{start_s}, {end_s}) overlaps frozen blind Cert range [{c0}, {c1})"
            )


@dataclass(frozen=True)
class E1Config:
    """Complete immutable configuration for one simulation run."""

    profile_name: str
    harq: HarqConfig = HarqConfig()
    contract: PeriodicContractConfig = PeriodicContractConfig()
    source_end_ns: int = 600 * SECOND
    drain_end_ns: int = 605 * SECOND
    gateways: int = GATEWAYS
    use_min_width_arithmetic: bool = False  # False for exact workcell_gateways_v1 full-slot regression
    quota_window_batches: int = 1  # 1=5ms batch, 2=10ms, 4=20ms (for E1b/E2)

    @property
    def profile(self) -> RadioProfile:
        return PROFILES[self.profile_name]

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
