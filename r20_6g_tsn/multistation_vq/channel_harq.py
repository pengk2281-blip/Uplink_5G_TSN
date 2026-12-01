"""Exogenous, policy-independent wireless channel fading and HARQ decode outcomes."""
from __future__ import annotations

import hashlib
import struct
from typing import Dict, List, Tuple

from r20_6g_tsn.multistation_vq.config import (
    HarqConfig,
    PERIOD_NS,
    RadioProfile,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import (
    MCS_TABLE_1,
    calculate_tbs,
)
from tools import check_mira_uplink_service as mira


# 5G-SMART Bosch factory shadowing step offsets relative to nominal profile MCS.
# 83% nominal (0 dB), 12% moderate shadowing (-2 MCS), 5% deep shadowing (-4 MCS).
# Transitions occur every 100 ms (20 batches) matching 5G-SMART D4.2 Fig. 31 0.1 s sampling.
_BOSCH_OFFSETS = (0, -2, -4)
_BOSCH_TRANSITION = (
    (0.92, 0.06, 0.02),  # from state 0 (nominal)
    (0.35, 0.55, 0.10),  # from state 1 (-2 MCS)
    (0.25, 0.35, 0.40),  # from state 2 (-4 MCS)
)


def _deterministic_u01(seed: int, *keys: int) -> float:
    """Map integer coordinates deterministically to [0, 1) without shared mutable RNG state."""
    packed = struct.pack(f"<{len(keys) + 1}q", seed, *keys)
    digest = hashlib.blake2b(packed, digest_size=8).digest()
    value = struct.unpack("<Q", digest)[0]
    return value / float(1 << 64)


class WirelessChannel:
    """Exogenous per-(batch, pos, gw) MCS and TB decode process.

    Crucially, channel fate depends ONLY on (radio_seed, batch, pos, gw) and the
    TB's HARQ attempt number, so scheduling decisions on other gateways never
    perturb the physical channel draw of a given (batch, pos, gw).
    """

    def __init__(self, profile: RadioProfile, harq: HarqConfig, gateways: int, total_batches: int):
        self.profile = profile
        self.harq = harq
        self.gateways = gateways
        self.total_batches = total_batches
        self._cap_cache: Dict[int, Tuple[int, ...]] = {}
        self._mcs_steps: List[List[int]] = []
        if harq.fading_mode == "bosch_step":
            self._build_bosch_fading()

    def _build_bosch_fading(self) -> None:
        # 100 ms coherence blocks = 20 batches of 5 ms
        n_blocks = (self.total_batches + 19) // 20 + 2
        for gw in range(self.gateways):
            state = 0
            seq = []
            for blk in range(n_blocks):
                mcs = max(0, min(28, self.profile.mcs + _BOSCH_OFFSETS[state]))
                seq.append(mcs)
                u = _deterministic_u01(self.harq.radio_seed, 777_001, gw, blk)
                probs = _BOSCH_TRANSITION[state]
                if u < probs[0]:
                    state = 0
                elif u < probs[0] + probs[1]:
                    state = 1
                else:
                    state = 2
            self._mcs_steps.append(seq)

    def mcs_at(self, gw: int, batch: int) -> int:
        if self.harq.fading_mode == "fixed":
            return self.profile.mcs
        blk = batch // 20
        return self._mcs_steps[gw][min(blk, len(self._mcs_steps[gw]) - 1)]

    def public_mcs_at(self, gw: int, batch: int) -> int:
        """Strictly causal public MCS observed before decision cut (1-batch SRS lag)."""
        if self.harq.fading_mode == "fixed":
            return self.profile.mcs
        obs_batch = max(0, batch - 1)
        return self.mcs_at(gw, obs_batch)

    def width_table(self, mcs: int) -> Tuple[int, ...]:
        if mcs not in self._cap_cache:
            qm, r_code = MCS_TABLE_1[mcs]
            prbs = self.profile.prbs
            table = [0]
            for w in range(1, prbs + 1):
                tbs = calculate_tbs(132 * w, qm, r_code)[0] // 8
                table.append(max(0, tbs - mira.TB_HEAD))
            self._cap_cache[mcs] = tuple(table)
        return self._cap_cache[mcs]

    def full_capacity(self, gw: int, batch: int) -> int:
        return self.width_table(self.mcs_at(gw, batch))[self.profile.prbs]

    def public_full_capacity(self, gw: int, batch: int) -> int:
        return self.width_table(self.public_mcs_at(gw, batch))[self.profile.prbs]

    def min_width_for_bytes(self, mcs: int, target_bytes: int, max_width: int | None = None) -> int:
        """Exact minimum PRB width achieving at least target_bytes (or max_width if capped)."""
        table = self.width_table(mcs)
        hi = self.profile.prbs if max_width is None else min(self.profile.prbs, max_width)
        if target_bytes <= 0:
            return 1
        lo = 1
        while lo < hi:
            mid = (lo + hi) // 2
            if table[mid] >= target_bytes:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def min_canonical_width(self, mcs: int, width: int) -> int:
        """Shrink width to the smallest PRB width with identical TBS capacity (no payload loss)."""
        table = self.width_table(mcs)
        cap = table[width]
        w = width
        while w > 1 and table[w - 1] == cap:
            w -= 1
        return w

    def decode_succeeds(self, gw: int, batch: int, pos: int, attempt: int) -> bool:
        """Evaluate TB CRC decode outcome.

        When bler_init == 0.0, always returns True.
        For attempt == 1 (initial tx), uses bler_init.
        For attempt >= 2 (HARQ retransmission), applies combining factor bler_retx_factor^(attempt-1).
        """
        if self.harq.bler_init <= 0.0:
            return True
        if attempt <= 1:
            bler = self.harq.bler_init
        else:
            bler = self.harq.bler_init * (self.harq.bler_retx_factor ** (attempt - 1))
        u = _deterministic_u01(self.harq.radio_seed, 999_001, batch, pos, gw, attempt)
        return u >= bler
