"""Strictly causal public demand tracker and explicit multi-component VQ ledger.

Invariant: Every state transition in this module uses ONLY public reports whose
publication timestamp strictly precedes the current scheduling cut (pub < cut),
plus the scheduler's own past issued grants and known public traffic contracts.
No private UE queue state, message IDs, or future arrivals ever enter this module.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from r20_6g_tsn.multistation_vq.config import (
    BASE_DECODE_DELAY_NS,
    PERIODIC_IP_BYTES,
    PERIODIC_PERIOD_NS,
    PERIODIC_TTL_NS,
    PeriodicContractConfig,
)
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_range


@dataclass
class InflightGrant:
    serial: int
    start_ns: int
    capacity_bytes: int
    feedback_public_ns: int
    is_retransmission: bool


class GatewayPublicState:
    """Causal public demand + explicit virtual queue state for one workcell gateway."""

    def __init__(self, gw: int, contract: PeriodicContractConfig):
        self.gw = gw
        self.contract = contract

        # Standard public SR / BSR state (matches replay_workcell_gateways.Demand)
        self.issued: int = 0
        self.last_issue_ns: int = -1
        self.sr_sample: int = -1
        self.sr_public: int = -1
        self.sr_serial: int = 0
        self.bsr_sample: int = -1
        self.bsr_public: int = -1
        self.bsr_serial: int = 0
        self.lower: int = 0
        self.upper: int = 0
        self.bsr_index: Optional[int] = None
        self.since: Optional[int] = None

        # Explicit causal in-flight grants & HARQ retry debt
        self.inflight: List[InflightGrant] = []
        self.post_bsr_acked_empty_cap: int = 0
        self.retry_debt_bytes: int = 0  # confirmed NACK bytes not yet covered by a new grant
        self.retry_count_pending: int = 0  # number of unrecovered NACK events
        self.last_empty_bsr_sample: int = -1

        # Public periodic wave tracking for causal (m,k)-firm window VQ
        self.current_wave_idx: int = -1
        self.current_wave_confirmed_bytes: int = 0
        self.current_wave_cleared_publicly: bool = False
        self.settled_wave_idx: int = -1
        self.wave_outcomes: Deque[int] = deque(maxlen=contract.elastic_window_m)
        # 1 = timely (publicly confirmed cleared before deadline), 0 = missed
        self.window_debt: int = 0  # owed consecutive timely waves before next miss is tolerable

    def inflight_capacity(self) -> int:
        return sum(g.capacity_bytes for g in self.inflight)

    def _uncovered_bsr_upper(self) -> int:
        # Subtract capacities of grants issued strictly after the latest BSR sample.
        # Note: failed grants that already returned NACK are removed from inflight and
        # added to retry_debt_bytes, so they do NOT falsely reduce remaining demand!
        post_bsr_cap = (
            sum(g.capacity_bytes for g in self.inflight if g.serial > self.bsr_serial)
            + self.post_bsr_acked_empty_cap
        )
        return max(0, self.upper - post_bsr_cap)

    def estimate(self) -> Tuple[int, Optional[str]]:
        """Publicly known uncovered demand bytes and source tag ('retry' | 'bsr' | 'sr' | None)."""
        if self.retry_debt_bytes > 0:
            return self.retry_debt_bytes + self._uncovered_bsr_upper(), "retry"
        rem = self._uncovered_bsr_upper()
        if rem > 0:
            return rem, "bsr"
        if self.sr_sample > self.bsr_sample and self.sr_serial == self.issued:
            return 1, "sr"
        return 0, None

    def update_since(self, now_ns: int) -> None:
        if not self.estimate()[0]:
            self.since = None
        elif self.since is None:
            self.since = now_ns

    def priority_time(self) -> int:
        assert self.since is not None
        return max(self.since, self.last_issue_ns)

    def _wave_bounds(self, wave_idx: int) -> Tuple[int, int]:
        release = self.contract.first_wave_offset_ns + wave_idx * PERIODIC_PERIOD_NS
        return release, release + PERIODIC_TTL_NS

    def sync_waves(self, cut_ns: int, feedback_ns: int) -> None:
        """Advance public periodic wave bookkeeping strictly causally up to cut_ns."""
        offset = self.contract.first_wave_offset_ns
        if cut_ns < offset:
            return
        active_wave = (cut_ns - offset) // PERIODIC_PERIOD_NS
        # Settle any past wave whose deadline + feedback has strictly passed before cut_ns
        while self.settled_wave_idx + 1 <= active_wave:
            w_idx = self.settled_wave_idx + 1
            release, due = self._wave_bounds(w_idx)
            # Only settle once all transmissions before due have had their feedback published
            if due + feedback_ns < cut_ns:
                if w_idx == self.current_wave_idx:
                    timely = int(self.current_wave_cleared_publicly)
                else:
                    timely = 0
                self.wave_outcomes.append(timely)
                self.settled_wave_idx = w_idx
                self._recompute_window_debt()
            else:
                break
        if active_wave > self.current_wave_idx:
            self.current_wave_idx = active_wave
            self.current_wave_confirmed_bytes = 0
            self.current_wave_cleared_publicly = False

    def _recompute_window_debt(self) -> None:
        """Compute causal (m,k)-firm window debt: owed timely waves before next miss is legal."""
        m = self.contract.elastic_window_m
        allowed_misses = m - self.contract.elastic_min_timely_k
        misses = sum(1 for x in self.wave_outcomes if x == 0)
        if misses == 0:
            self.window_debt = 0
            return
        if misses > allowed_misses:
            # Already in violation; maximum urgency
            self.window_debt = m
            return
        # Find the oldest miss inside the trailing window; we must remain timely until it ages out
        outcomes_list = list(self.wave_outcomes)
        oldest_miss_pos = outcomes_list.index(0)
        age_from_end = len(outcomes_list) - 1 - oldest_miss_pos
        # Remaining waves until oldest miss leaves the m-wave sliding window
        self.window_debt = max(0, (m - 1) - age_from_end)

    def in_active_periodic_window(self, cut_ns: int) -> Tuple[bool, int]:
        """Return (is_in_wave_window, remaining_time_ns_to_deadline)."""
        if self.current_wave_idx < 0:
            return False, PERIODIC_TTL_NS
        release, due = self._wave_bounds(self.current_wave_idx)
        if release <= cut_ns < due and not self.current_wave_cleared_publicly:
            return True, due - cut_ns
        return False, PERIODIC_TTL_NS

    def observe_sr(self, pub_ns: int, sample_ns: int, serial: int) -> None:
        if sample_ns > self.sr_sample:
            self.sr_sample = sample_ns
            self.sr_public = pub_ns
            self.sr_serial = serial
        self.update_since(pub_ns)

    def observe_ack_bsr(
        self,
        pub_ns: int,
        sample_ns: int,
        serial: int,
        bsr_idx: Optional[int],
        delivered_bytes: int,
        decode_ready_ns: int,
    ) -> None:
        """Process public HARQ ACK (+ piggybacked BSR if TB was non-empty)."""
        # Retire the acknowledged in-flight grant
        retired_cap = 0
        kept = []
        for g in self.inflight:
            if g.serial == serial:
                retired_cap += g.capacity_bytes
            else:
                kept.append(g)
        self.inflight = kept
        if bsr_idx is None and serial > self.bsr_serial:
            self.post_bsr_acked_empty_cap += retired_cap
        if delivered_bytes > 0:
            # Attribute confirmed bytes to active periodic wave if decoded before its deadline
            if self.current_wave_idx >= 0:
                release, due = self._wave_bounds(self.current_wave_idx)
                if sample_ns >= release and decode_ready_ns <= due:
                    self.current_wave_confirmed_bytes += delivered_bytes
                    if self.current_wave_confirmed_bytes >= PERIODIC_IP_BYTES:
                        self.current_wave_cleared_publicly = True
        if bsr_idx is not None and sample_ns > self.bsr_sample:
            self.bsr_sample = sample_ns
            self.bsr_public = pub_ns
            self.bsr_serial = serial
            self.bsr_index = bsr_idx
            self.post_bsr_acked_empty_cap = 0
            lo, hi = bsr_range(bsr_idx, 5)
            self.lower = lo
            self.upper = lo if hi is None else hi
            if self.upper == 0:
                self.last_empty_bsr_sample = sample_ns
                # Empty BSR sampled after wave release and received before wave due confirms wave cleared
                if self.current_wave_idx >= 0:
                    release, due = self._wave_bounds(self.current_wave_idx)
                    if sample_ns >= release and decode_ready_ns <= due:
                        self.current_wave_cleared_publicly = True
        self.update_since(pub_ns)

    def observe_nack(self, pub_ns: int, sample_ns: int, serial: int, failed_capacity_bytes: int) -> None:
        """Process public HARQ NACK (CRC decode failure): shift capacity from inflight to retry debt."""
        self.inflight = [g for g in self.inflight if g.serial != serial]
        self.retry_debt_bytes += failed_capacity_bytes
        self.retry_count_pending += 1
        self.update_since(pub_ns)

    def commit_grant(
        self, start_ns: int, capacity_bytes: int, feedback_public_ns: int
    ) -> Tuple[int, bool]:
        """Record a newly issued grant; consume pending retry debt first if present."""
        self.issued += 1
        self.last_issue_ns = start_ns
        is_retx = False
        if self.retry_debt_bytes > 0:
            is_retx = True
            self.retry_debt_bytes = max(0, self.retry_debt_bytes - capacity_bytes)
            if self.retry_count_pending > 0:
                self.retry_count_pending -= 1
        self.inflight.append(
            InflightGrant(
                serial=self.issued,
                start_ns=start_ns,
                capacity_bytes=capacity_bytes,
                feedback_public_ns=feedback_public_ns,
                is_retransmission=is_retx,
            )
        )
        self.update_since(start_ns)
        return self.issued, is_retx


class VQLedger:
    """Cell-wide strictly causal virtual queue ledger across all gateways."""

    def __init__(self, gateways: int, contract: PeriodicContractConfig):
        self.gateways = gateways
        self.contract = contract
        self.states: List[GatewayPublicState] = [
            GatewayPublicState(gw, contract) for gw in range(gateways)
        ]

    def sync_all(self, cut_ns: int, feedback_ns: int) -> None:
        for st in self.states:
            st.sync_waves(cut_ns, feedback_ns)

    def has_inflight_at_cut(self) -> bool:
        return any(bool(st.inflight) for st in self.states)

    def has_retry_debt_at_cut(self) -> bool:
        return any(st.retry_debt_bytes > 0 for st in self.states)

    def has_window_debt_at_cut(self) -> bool:
        return any(st.window_debt > 0 for st in self.states)

    def active_gateways(self, slot: int) -> List[int]:
        """Return publicly active gateways in circular tie-break order starting at slot % G."""
        active = []
        for delta in range(self.gateways):
            gw = (slot + delta) % self.gateways
            if self.states[gw].estimate()[0] > 0:
                active.append(gw)
        return active

    def snapshot_vq(self, cut_ns: int) -> List[dict]:
        """Compact causal VQ feature vector per gateway (for diagnostics and future E2 RL)."""
        rows = []
        for st in self.states:
            est, kind = st.estimate()
            in_wave, rem_wave = st.in_active_periodic_window(cut_ns)
            age_ns = 0 if st.since is None else max(0, cut_ns - st.since)
            rows.append(
                {
                    "gw": st.gw,
                    "estimate_bytes": est,
                    "source": kind,
                    "inflight_bytes": st.inflight_capacity(),
                    "inflight_count": len(st.inflight),
                    "retry_debt_bytes": st.retry_debt_bytes,
                    "retry_pending": st.retry_count_pending,
                    "window_debt": st.window_debt,
                    "mandatory": self.contract.is_mandatory(st.gw),
                    "in_wave": in_wave,
                    "wave_rem_ns": rem_wave,
                    "wave_confirmed_bytes": st.current_wave_confirmed_bytes,
                    "age_ns": age_ns,
                }
            )
        return rows
