"""Matched strictly causal non-learning baselines (fixed, round_robin, edf_history, vq_dpp)."""
from __future__ import annotations

from typing import List, Optional

from r20_6g_tsn.multistation_vq.channel_harq import WirelessChannel
from r20_6g_tsn.multistation_vq.config import PERIODIC_IP_BYTES, PERIODIC_TTL_NS
from r20_6g_tsn.multistation_vq.vq_ledger import VQLedger


class FixedBaseline:
    """Cyclic fixed reservation over gateways 0..G-1."""

    name = "fixed"
    is_fixed = True

    def select_gateway(
        self,
        batch: int,
        pos: int,
        cut_ns: int,
        slot: int,
        candidates: List[int],
        ledger: VQLedger,
        channel: WirelessChannel,
        already_assigned: List[Optional[int]],
    ) -> Optional[int]:
        return slot % ledger.gateways


class RoundRobinBaseline:
    """Work-conserving skip-idle round-robin over publicly active gateways."""

    name = "round_robin"
    is_fixed = False

    def select_gateway(
        self,
        batch: int,
        pos: int,
        cut_ns: int,
        slot: int,
        candidates: List[int],
        ledger: VQLedger,
        channel: WirelessChannel,
        already_assigned: List[Optional[int]],
    ) -> Optional[int]:
        return candidates[0] if candidates else None


class EDFHistoryBaseline:
    """Strong non-VQ history heuristic matching workcell_gateways_v1 'history' policy.

    Serves the publicly active gateway with earliest priority_time = max(since, last_issue_ns),
    with stable circular tie-breaking inherited from candidates order.
    """

    name = "edf_history"
    is_fixed = False

    def select_gateway(
        self,
        batch: int,
        pos: int,
        cut_ns: int,
        slot: int,
        candidates: List[int],
        ledger: VQLedger,
        channel: WirelessChannel,
        already_assigned: List[Optional[int]],
    ) -> Optional[int]:
        if not candidates:
            return None
        return min(candidates, key=lambda gw: ledger.states[gw].priority_time())


class VQDPPBaseline:
    """Non-learning Lyapunov Drift-Plus-Penalty (VQ-DPP) baseline using causal VQLedger.

    Uses ONLY public virtual queue states (window contract debt, HARQ retry debt,
    fresh SR async arrival signal, uncovered demand, and public MCS capacity) to
    prioritize gateways across cross-batch HARQ and mixed periodic/async contention.
    """

    name = "vq_dpp"
    is_fixed = False

    def __init__(
        self,
        w_mandatory: float = 4.0,
        w_window_debt: float = 3.5,
        w_retry: float = 3.0,
        w_fresh_sr: float = 6.0,
        w_age: float = 2.0,
        w_backlog: float = 0.5,
    ):
        self.w_mandatory = w_mandatory
        self.w_window_debt = w_window_debt
        self.w_retry = w_retry
        self.w_fresh_sr = w_fresh_sr
        self.w_age = w_age
        self.w_backlog = w_backlog

    def _score(
        self,
        gw: int,
        batch: int,
        cut_ns: int,
        ledger: VQLedger,
        channel: WirelessChannel,
    ) -> float:
        st = ledger.states[gw]
        est_bytes, kind = st.estimate()
        pub_cap = max(1, channel.public_full_capacity(gw, batch))
        in_wave, rem_wave_ns = st.in_active_periodic_window(cut_ns)

        # 1. Fresh bare SR (likely an async 50 ms PressState) carries sharp short-deadline urgency
        fresh_sr_term = self.w_fresh_sr if kind == "sr" else 0.0

        # 2. Public waiting age normalized by 50 ms async TTL
        age_ms = 0.0 if st.since is None else max(0.0, (cut_ns - st.since) / 1_000_000.0)
        age_term = self.w_age * min(4.0, age_ms / 50.0)

        # 3. HARQ retry debt term (unrecovered NACK requires prompt retransmission before TTL)
        retry_slots = st.retry_debt_bytes / float(pub_cap)
        retry_term = self.w_retry * min(3.0, retry_slots)

        # 4. Periodic contract / (m,k)-firm sliding-window VQ urgency inside active wave
        periodic_term = 0.0
        if in_wave:
            rem_bytes = max(
                0,
                PERIODIC_IP_BYTES - st.current_wave_confirmed_bytes - st.inflight_capacity(),
            )
            rem_slots_needed = rem_bytes / float(pub_cap)
            rem_time_batches = max(0.5, rem_wave_ns / 5_000_000.0)
            # Pressure ratio: required slots vs remaining batches (each batch has 2 cell slots)
            pressure = min(4.0, rem_slots_needed / max(1.0, rem_time_batches / 4.5))
            if ledger.contract.is_mandatory(gw):
                periodic_term = self.w_mandatory * (1.0 + pressure)
            elif st.window_debt > 0:
                # Elastic gateway owes timely waves under (m,k)-firm contract -> elevate priority!
                periodic_term = self.w_window_debt * (1.0 + st.window_debt / 2.0) * (0.6 + pressure)
            else:
                # Elastic gateway currently has slack in its (m,k) window -> lower priority than urgent async/mandatory
                periodic_term = 0.6 * pressure

        # 5. Uncovered backlog normalized by slot capacity (weighted by service rate = MaxWeight)
        backlog_term = self.w_backlog * min(3.0, est_bytes / float(pub_cap))

        return fresh_sr_term + age_term + retry_term + periodic_term + backlog_term

    def select_gateway(
        self,
        batch: int,
        pos: int,
        cut_ns: int,
        slot: int,
        candidates: List[int],
        ledger: VQLedger,
        channel: WirelessChannel,
        already_assigned: List[Optional[int]],
    ) -> Optional[int]:
        if not candidates:
            return None
        # Maximize Lyapunov drift score; preserve circular candidate order on exact ties
        best_gw = candidates[0]
        best_score = self._score(best_gw, batch, cut_ns, ledger, channel)
        for gw in candidates[1:]:
            sc = self._score(gw, batch, cut_ns, ledger, channel)
            if sc > best_score:
                best_score = sc
                best_gw = gw
        return best_gw
