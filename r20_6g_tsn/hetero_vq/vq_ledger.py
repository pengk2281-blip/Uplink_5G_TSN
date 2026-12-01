"""Strictly causal per-UE public demand and Lyapunov SLA virtual queue ledger."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, PERIOD_NS, TrafficClassSpec, UDP_IPV4_BYTES
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_range


@dataclass
class InflightTB:
    serial: int
    start_ns: int
    capacity_bytes: int
    feedback_pub_ns: int
    is_retx: bool


class UEPublicLedger:
    """Causal public view for a single UE (strictly pub_ns < cut_ns)."""

    def __init__(
        self,
        ue: int,
        spec: TrafficClassSpec,
        public_phase_anchor_ns: Optional[int],
        episode_duration_ns: int,
    ):
        self.ue = ue
        self.spec = spec
        self.episode_duration_ns = episode_duration_ns

        # Standard public SR / BSR state
        self.issued: int = 0
        self.last_issue_ns: int = -1
        self.sr_sample_ns: int = -1
        self.sr_public_ns: int = -1
        self.sr_serial: int = 0
        self.bsr_sample_ns: int = -1
        self.bsr_public_ns: int = -1
        self.bsr_serial: int = 0
        self.lower_bytes: int = 0
        self.upper_bytes: int = 0
        self.since_ns: Optional[int] = None

        # Causal HARQ & in-flight accounting
        self.inflight: List[InflightTB] = []
        self.post_bsr_empty_ack_cap: int = 0
        self.retry_debt_bytes: int = 0
        self.retry_pending_count: int = 0

        # Causal fragment progress & Lyapunov Virtual Queues
        self.acked_bytes_since_empty: int = 0
        self.vq_sla_debt: float = 0.0
        self.vq_starvation: float = 0.0
        self.public_completed_periods: int = 0
        self.public_missed_periods: int = 0

        # Public TSCAI periodic cycle tracker (zero private jitter or future state)
        self.phase_anchor_ns: Optional[int] = public_phase_anchor_ns
        self.settled_period_idx: int = -1
        self.timely_cycles_nwtt: Set[int] = set()
        self.msg_pkt_done_counts: Dict[Tuple[int, int], int] = {}
        self.last_cut_ns: int = 0

    @property
    def nominal_msg_ip_bytes(self) -> int:
        app_b = self.spec.payload_choices_B[-1]
        return app_b + UDP_IPV4_BYTES

    @property
    def mean_msg_ip_bytes(self) -> int:
        avg_app = sum(self.spec.payload_choices_B) // len(self.spec.payload_choices_B)
        return avg_app + UDP_IPV4_BYTES

    @property
    def nominal_deadline_ns(self) -> int:
        return self.spec.deadline_choices_ns[0]

    @property
    def max_deadline_ns(self) -> int:
        return max(self.spec.deadline_choices_ns)

    def inflight_bytes(self) -> int:
        return sum(tb.capacity_bytes for tb in self.inflight)

    def _active_unreported_tscai_bytes(self) -> int:
        """Causal 3GPP TS 23.501 TSCAI periodic burst arrivals in (bsr_sample_ns, last_cut_ns - 400us]."""
        if not self.spec.is_periodic or self.phase_anchor_ns is None:
            return 0
        cut_ns = self.last_cut_ns
        if cut_ns < self.phase_anchor_ns + 400_000:
            return 0
        period = self.spec.period_ns
        ttl = self.nominal_deadline_ns
        max_k = (min(cut_ns - 400_000, self.episode_duration_ns - 1) - self.phase_anchor_ns) // period
        if max_k < 0:
            return 0
        # Only active cycles that arrived after bsr_sample_ns and have not yet expired at the UE
        min_k = max(0, (cut_ns - ttl - self.phase_anchor_ns) // period)
        total = 0
        for k in range(min_k, max_k + 1):
            rel_k = self.phase_anchor_ns + k * period
            if rel_k >= self.episode_duration_ns:
                break
            if rel_k <= self.bsr_sample_ns:
                continue
            if rel_k + 400_000 <= cut_ns and rel_k + ttl > cut_ns - 500_000:
                if k not in self.timely_cycles_nwtt:
                    total += self.nominal_msg_ip_bytes
        return total

    def _uncovered_bsr(self) -> int:
        # If last BSR reported bytes from an old periodic cycle that has already expired by cut_ns,
        # clear stale upper_bytes when drop_expired_at_ue applies.
        eff_upper = self.upper_bytes
        if (
            self.spec.is_periodic
            and self.phase_anchor_ns is not None
            and self.bsr_sample_ns >= 0
            and self.last_cut_ns - self.bsr_sample_ns >= self.nominal_deadline_ns
        ):
            eff_upper = 0
        gross = eff_upper + self._active_unreported_tscai_bytes()
        booked = (
            sum(
                tb.capacity_bytes
                for tb in self.inflight
                if tb.serial > self.bsr_serial and not tb.is_retx
            )
            + self.post_bsr_empty_ack_cap
        )
        return max(0, gross - booked)

    def estimate(self) -> Tuple[int, Optional[str]]:
        if self.retry_debt_bytes > 0:
            return self.retry_debt_bytes + self._uncovered_bsr(), "retry"
        rem = self._uncovered_bsr()
        if rem > 0:
            return rem, "bsr"
        if self.sr_sample_ns > self.bsr_sample_ns and self.sr_serial == self.issued:
            return self.nominal_msg_ip_bytes, "sr"
        return 0, None

    def _refresh_since(self, now_ns: int) -> None:
        est, _ = self.estimate()
        if est <= 0:
            self.since_ns = None
            self.acked_bytes_since_empty = 0
        elif self.since_ns is None:
            self.since_ns = now_ns

    def observe_nwtt_egress(
        self, seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int
    ) -> None:
        """Record co-located NW-TT TSN egress completion strictly before cut_ns."""
        key = (self.ue, seq_in_ue)
        cnt = self.msg_pkt_done_counts.get(key, 0) + 1
        self.msg_pkt_done_counts[key] = cnt
        if cnt >= num_packets:
            self.msg_pkt_done_counts.pop(key, None)
            if egress_end_ns <= due_ns:
                if self.spec.is_periodic:
                    self.timely_cycles_nwtt.add(seq_in_ue)
                else:
                    self.vq_starvation = max(0.0, self.vq_starvation - 0.85)
            else:
                if not self.spec.is_periodic:
                    self.vq_starvation = min(8.0, self.vq_starvation + 0.50)

    def sync_vq(self, cut_ns: int, feedback_delay_ns: int) -> None:
        """Causally update TSCAI clock, PUCCH SR DTX clearance, and Lyapunov SLA virtual queue."""
        self.last_cut_ns = cut_ns

        # Causal PUCCH SR DTX check for previous batch's U1 opportunity (sample = prev_base + 4.5ms, pub = prev_base + 5.0ms < cut_ns):
        # If this UE was NOT granted in the previous batch, had no in-flight TB, and did NOT emit a positive SR
        # at prev_u1_sample_ns, then its UE buffer at prev_u1_sample_ns was 0 (e.g., expired via PDCP discardTimer).
        if cut_ns >= PERIOD_NS + 500_000 and not self.spec.is_periodic:
            prev_base_ns = ((cut_ns - 500_000) // PERIOD_NS - 1) * PERIOD_NS
            prev_u1_sample_ns = prev_base_ns + 4_500_000
            was_scheduled_prev = self.last_issue_ns >= prev_base_ns
            if not was_scheduled_prev and not self.inflight and self.sr_sample_ns < prev_u1_sample_ns:
                self.upper_bytes = 0
                self.lower_bytes = 0
                self.post_bsr_empty_ack_cap = 0
                self.sr_serial = -1
                self.since_ns = None
                self.acked_bytes_since_empty = 0

        # Under public RRC PDCP discardTimer, any surviving head-of-line packet cannot be older than max_deadline_ns
        if not self.spec.is_periodic and self.since_ns is not None:
            min_valid_since = cut_ns - self.max_deadline_ns + 3_000_000
            if self.since_ns < min_valid_since:
                self.since_ns = min_valid_since

        self._refresh_since(cut_ns)
        if not self.spec.is_periodic or not self.spec.is_protected_sla:
            return
        if self.phase_anchor_ns is None:
            return
        period = self.spec.period_ns
        ttl = self.nominal_deadline_ns
        allow_miss_rate = max(0.0, 1.0 - self.spec.sla_target_timely)

        while True:
            idx = self.settled_period_idx + 1
            rel = self.phase_anchor_ns + idx * period
            if rel >= self.episode_duration_ns:
                break
            due = rel + ttl
            # By cut_ns >= due + feedback_delay_ns (500 us > max 400 us sensor jitter),
            # the cycle's deadline and all pre-deadline TSN frames are strictly in the past (< cut_ns).
            if due + feedback_delay_ns <= cut_ns:
                cleared = idx in self.timely_cycles_nwtt
                self.timely_cycles_nwtt.discard(idx)
                miss_ind = 0.0 if cleared else 1.0
                # Standard Lyapunov reliability virtual queue recursion:
                # Q(t+1) = max(0, Q(t) + I{miss} - epsilon)
                self.vq_sla_debt = max(0.0, self.vq_sla_debt + miss_ind - allow_miss_rate)
                self.public_completed_periods += 1
                if not cleared:
                    self.public_missed_periods += 1
                self.settled_period_idx = idx
            else:
                break

    def record_batch_deferral(self) -> None:
        """Increment async fairness deficit when a publicly active async UE receives no grant."""
        if not self.spec.is_periodic and self.estimate()[0] > 0:
            self.vq_starvation = min(8.0, self.vq_starvation + 0.25)

    def observe_sr(self, pub_ns: int, sample_ns: int, serial: int) -> None:
        if sample_ns > self.sr_sample_ns:
            self.sr_sample_ns = sample_ns
            self.sr_public_ns = pub_ns
            self.sr_serial = serial
        self._refresh_since(pub_ns)

    def observe_ack(
        self,
        pub_ns: int,
        sample_ns: int,
        serial: int,
        bsr_idx: Optional[int],
        delivered_bytes: int,
    ) -> None:
        retired_cap = 0
        kept = []
        for tb in self.inflight:
            if tb.serial == serial:
                retired_cap += tb.capacity_bytes
            else:
                kept.append(tb)
        self.inflight = kept
        if bsr_idx is None and serial > self.bsr_serial:
            self.post_bsr_empty_ack_cap += retired_cap

        if delivered_bytes > 0:
            self.acked_bytes_since_empty += delivered_bytes
            if not self.spec.is_periodic and self.acked_bytes_since_empty >= self.mean_msg_ip_bytes:
                # Completed at least one async message; if backlog remains, refresh HOL age anchor
                self.acked_bytes_since_empty = 0
                if self.since_ns is not None:
                    self.since_ns = min(pub_ns, self.since_ns + 10_000_000)

        if bsr_idx is not None and sample_ns > self.bsr_sample_ns:
            self.bsr_sample_ns = sample_ns
            self.bsr_public_ns = pub_ns
            self.bsr_serial = serial
            self.post_bsr_empty_ack_cap = 0
            lo, hi = bsr_range(bsr_idx, 5)
            self.lower_bytes = lo
            self.upper_bytes = lo if hi is None else hi
            if self.upper_bytes == 0:
                self.acked_bytes_since_empty = 0
        self._refresh_since(pub_ns)

    def observe_nack(self, pub_ns: int, sample_ns: int, serial: int, failed_cap_bytes: int) -> None:
        self.inflight = [tb for tb in self.inflight if tb.serial != serial]
        self.retry_debt_bytes += failed_cap_bytes
        self.retry_pending_count += 1
        self._refresh_since(pub_ns)

    def commit_grant(
        self, start_ns: int, capacity_bytes: int, feedback_pub_ns: int
    ) -> Tuple[int, bool]:
        self.issued += 1
        self.last_issue_ns = start_ns
        is_retx = False
        if self.retry_debt_bytes > 0:
            is_retx = True
            self.retry_debt_bytes = max(0, self.retry_debt_bytes - capacity_bytes)
            if self.retry_pending_count > 0:
                self.retry_pending_count -= 1
        self.inflight.append(
            InflightTB(
                serial=self.issued,
                start_ns=start_ns,
                capacity_bytes=capacity_bytes,
                feedback_pub_ns=feedback_pub_ns,
                is_retx=is_retx,
            )
        )
        self._refresh_since(start_ns)
        return self.issued, is_retx

    def estimated_remaining_ns(self, cut_ns: int) -> int:
        """Publicly estimated remaining deadline budget from TSCAI phase or visible request age."""
        if self.spec.is_periodic and self.phase_anchor_ns is not None:
            period = self.spec.period_ns
            if cut_ns >= self.phase_anchor_ns:
                # Active periodic cycle index whose release <= cut_ns
                k = (cut_ns - self.phase_anchor_ns) // period
                # If already cleared on NW-TT, check whether an older unsettled backlog exists
                if k in self.timely_cycles_nwtt and self.estimate()[0] <= 0:
                    return self.nominal_deadline_ns
                rel_k = self.phase_anchor_ns + k * period
                due_k = rel_k + self.nominal_deadline_ns
                return due_k - cut_ns
        if self.since_ns is None:
            return self.nominal_deadline_ns
        # Stochastic arrival occurred ~2.5 ms on average before PUCCH SR sample
        elapsed = max(0, cut_ns - self.since_ns) + 2_500_000
        return self.nominal_deadline_ns - elapsed

    def completion_ratio(self) -> float:
        """Publicly known fraction of a multi-grant message already ACKed."""
        nom = max(1, self.nominal_msg_ip_bytes)
        return min(0.99, self.acked_bytes_since_empty / float(nom))


class HeteroVQLedger:
    """Cell-wide strictly causal public demand & VQ state across all 16 UEs."""

    def __init__(self, cfg: CellConfig):
        self.cfg = cfg
        self.ues: List[UEPublicLedger] = []
        for ue in range(cfg.num_ues):
            spec = cfg.class_of_ue(ue)
            pub_phase: Optional[int] = None
            if spec.is_periodic:
                idx = spec.ue_ids.index(ue)
                phase_batches = (idx * (spec.period_ns // PERIOD_NS)) // max(1, len(spec.ue_ids))
                pub_phase = phase_batches * PERIOD_NS
            self.ues.append(UEPublicLedger(ue, spec, pub_phase, cfg.episode_duration_ns))

    def sync_all(self, cut_ns: int) -> None:
        fb = self.cfg.channel.feedback_delay_ns
        for st in self.ues:
            st.sync_vq(cut_ns, fb)

    def eligible_ues(self, batch: int, excluded: set[int]) -> List[int]:
        n = len(self.ues)
        out = []
        for d in range(n):
            ue = (batch + d) % n
            if ue in excluded:
                continue
            if self.ues[ue].estimate()[0] > 0:
                out.append(ue)
        return out

    def any_inflight(self) -> bool:
        return any(bool(u.inflight) for u in self.ues)
