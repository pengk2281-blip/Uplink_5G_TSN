"""Stage C3 Physics Realism, Bidirectional Shock-Recovery, Literature-Style Baseline & Exact Statistics.

Zero edits to any locked E4 / E4.1 / E5 / C1 / C2 files. Provides:
1. `PerCycleJitterCrossTrafficTSNPort`: Subclass of `TSNEgressPort` implementing:
   - True per-cycle independent `±gptp_jitter_us` gPTP clock phase jitter on every 5 ms TAS gate window
     (fixing Red-Team E4 episode-constant offset).
   - True exogenous wired industrial Ethernet cross-traffic frames injected directly into the shared
     320 us TAS bridge port queue (non-preemptive wire contention, fixing Red-Team E3 window shrinking).
2. `run_episode_c3_extended`: Bit-exact mirror of `env.run_episode` supporting:
   - Custom TSN egress port (per-cycle gPTP jitter + exogenous wired cross-traffic),
   - Time-varying HARQ feedback delay `feedback_delay_fn(batch)` for true bidirectional RTT shock-and-recovery
     (`1 ms -> +5 ms [1.5..3.5 s] -> 1 ms [3.5..5.0 s]`, fixing Red-Team E5),
   - All-message deadline-censored E2E delay `p99_e2e_delay_censored_ms` alongside completed-only P99
     (eliminating selection bias from dropped slow messages, fixing Red-Team F7),
   - Optional 250 ms windowed trajectory capture for bidirectional shock-and-recovery plotting.
3. `BidirectionalBLERChannel` & `OLLAInspiredChannel` (honest naming, zero false frequency-selective claims).
4. `make_pure_sla_tighten_cfg`: Pure SLA tightening (`PLC 99%, Vision 95%, 0 dB` SINR, fixing Red-Team F4).
5. `JointWindowReservationRule`: Published-style TSCAI periodic window reservation + residual aperiodic
   packing baseline (Becker-inspired joint periodic-event scheduling, fixing Red-Team F6).
6. Statistically exact bootstrap utilities (`paired_episode_bootstrap`, `rl_vs_deterministic_bootstrap`,
   `format_boot_p` avoiding `p = 0.00000`, fixing Red-Team C5 & F10).
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import hashlib
import math
import random
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    MS,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    TSNGateConfig,
    TrafficClassSpec,
    US,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import (
    EpisodeResult,
    GrantSpec,
    HeteroPolicy,
    _PendingRadioReport,
    _PrivateUEBuffer,
)
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import causal_periodic_feasibility
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    EgressPacket,
    InFCorrelatedChannel,
    TSNEgressPort,
    generate_workload,
    keyed_normal,
    keyed_u01,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


# ---------------------------------------------------------------------------
# 1. True Per-Cycle gPTP Jitter + Exogenous Wired Cross-Traffic TSN Egress Port
# ---------------------------------------------------------------------------

class PerCycleJitterCrossTrafficTSNPort(TSNEgressPort):
    """IEEE 802.1Qbv TAS bridge port with:
    - Independent per-cycle gPTP clock phase jitter in `[-gptp_jitter_us, +gptp_jitter_us]`, AND
    - Real exogenous wired industrial Ethernet cross-traffic frames queued non-preemptively in the
      same 320 us TAS gate window (priority 0 = high-priority wired control cross-traffic, priority 1
      = wireless motion_plc, priority 2 = wireless async_event, priority 3 = wireless vision_sensor;
      or shared priority 0 with motion_plc when `wired_prio_above_wireless=False`).
    """

    def __init__(
        self,
        tsn: TSNGateConfig,
        gated: bool = True,
        split: str = "dev",
        episode_id: int = 0,
        gptp_jitter_us: int = 0,
        wired_prio_above_wireless: bool = True,
    ):
        super().__init__(tsn=tsn, gated=gated)
        self.split = split
        self.episode_id = int(episode_id)
        self.gptp_jitter_us = int(gptp_jitter_us)
        self.wired_prio_above_wireless = bool(wired_prio_above_wireless)
        if wired_prio_above_wireless:
            self.PRIO_MAP = {"wired_xt": 0, "motion_plc": 1, "async_event": 2, "vision_sensor": 3}
            self.queues = (deque(), deque(), deque(), deque())
        else:
            self.PRIO_MAP = {"motion_plc": 0, "wired_xt": 1, "async_event": 2, "vision_sensor": 3}
            self.queues = (deque(), deque(), deque(), deque())

    def cycle_window_bounds(self, k: int) -> Tuple[int, int]:
        cyc = self.tsn.cycle_ns
        if self.gptp_jitter_us > 0:
            u = keyed_u01(f"gptp_cyc_{self.split}", self.episode_id, "k", k)
            jit_ns = int(round((2.0 * u - 1.0) * self.gptp_jitter_us * US))
        else:
            jit_ns = 0
        off = max(20 * US, self.tsn.window_open_offset_ns + jit_ns)
        win_open = k * cyc + off
        win_close = win_open + self.tsn.window_duration_ns
        return win_open, win_close

    def earliest_gate_start(self, t_earliest: int, dur_ns: int) -> int:
        if not self.gated:
            return t_earliest
        if dur_ns > self.tsn.window_duration_ns:
            raise ValueError(
                f"frame duration {dur_ns} ns exceeds TAS window {self.tsn.window_duration_ns} ns"
            )
        cyc = self.tsn.cycle_ns
        k = max(0, (t_earliest - self.tsn.window_open_offset_ns - self.gptp_jitter_us * US) // cyc)
        while True:
            win_open, win_close = self.cycle_window_bounds(k)
            start = max(t_earliest, win_open)
            if start + dur_ns <= win_close:
                return start
            k += 1


def generate_wired_cross_traffic_packets(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    frames_per_cycle: int = 3,
    frame_wire_bytes: int = 375,
) -> List[EgressPacket]:
    """Generate deterministic exogenous wired industrial Ethernet cross-traffic frames per 5 ms TAS cycle.

    At 100 Mbps (`1 byte = 80 ns`):
    - `frames_per_cycle=3, frame_wire_bytes=375` -> `1,125 B/cycle = 90 us/cycle` (~28.1% of 320 us TAS window;
      combined with ~28.2% wireless load -> ~56.3% total TAS wire utilization).
    - `frames_per_cycle=4, frame_wire_bytes=440` -> `1,760 B/cycle = 140.8 us/cycle` (~44.0% of 320 us TAS window;
      combined with ~28.2% wireless load -> ~72.2% total TAS wire utilization).
    """
    pkts: List[EgressPacket] = []
    cyc = cfg.tsn.cycle_ns
    n_cycles = (cfg.episode_duration_ns + cfg.drain_duration_ns) // cyc + 2
    msg_id_base = -1_000_000
    for k in range(n_cycles):
        base_open = k * cyc + cfg.tsn.window_open_offset_ns
        for f_idx in range(frames_per_cycle):
            # Wired cross-traffic arrives slightly before or at TAS gate opening (real industrial PLC/HMI bridge ingress)
            u_arr = keyed_u01(f"wired_xt_{split}", episode_id, k, f_idx)
            ready_ns = max(0, base_open - int(round(u_arr * 80 * US)))
            dummy_msg = AppMessage(
                msg_id=msg_id_base - (k * 16 + f_idx),
                ue=-1,
                class_name="wired_xt",
                seq_in_ue=k * 16 + f_idx,
                born_ns=ready_ns,
                due_ns=ready_ns + 5 * MS,
                app_bytes=max(14, frame_wire_bytes - 70),
            )
            pkts.append(EgressPacket(msg=dummy_msg, pkt_idx=0, payload_bytes=max(14, frame_wire_bytes - 70), ready_ns=ready_ns))
    return pkts


# ---------------------------------------------------------------------------
# 2. Extended Episode Runner (Deadline-Censored P99 + Time-Varying RTT + Real TSN)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExtendedEpisodeResult:
    """Extends frozen `EpisodeResult` with deadline-censored all-message P99 & optional trajectory."""

    base: EpisodeResult
    completed_msg_frac: float
    p99_e2e_delay_censored_ms: float
    mean_e2e_delay_censored_ms: float
    plc_p99_completed_ms: float
    plc_p99_censored_ms: float
    async_p99_completed_ms: float
    async_p99_censored_ms: float
    wired_xt_frames_sent: int
    window_trace: Tuple[dict, ...]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return float(sorted_vals[idx])


def run_episode_c3_extended(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    policy: HeteroPolicy,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    custom_messages: Optional[Sequence[AppMessage]] = None,
    custom_channel: Optional[InFCorrelatedChannel] = None,
    gptp_jitter_us: int = 0,
    wired_xt_frames_per_cycle: int = 0,
    wired_xt_wire_bytes: int = 375,
    wired_prio_above_wireless: bool = True,
    feedback_delay_fn: Optional[Callable[[int], int]] = None,
    record_window_trace: bool = False,
    trace_window_batches: int = 50,
    verify_batch_tsn: bool = True,
) -> ExtendedEpisodeResult:
    """Bit-exact causal extension of `env.run_episode` supporting per-cycle gPTP jitter, exogenous
    wired TSN cross-traffic, time-varying HARQ feedback delay, and deadline-censored delay metrics."""
    seed_cfg.verify_access(split, episode_id, allow_cert=allow_cert)
    policy.reset(cfg)

    messages = (
        list(custom_messages)
        if custom_messages is not None
        else generate_workload(split=split, episode_id=episode_id, cfg=cfg)
    )
    total_batches = cfg.total_batches
    channel = (
        custom_channel
        if custom_channel is not None
        else InFCorrelatedChannel(
            split=split,
            episode_id=episode_id,
            num_ues=cfg.num_ues,
            total_batches=cfg.total_batches,
            cfg=cfg.channel,
            sinr_offset_db=sinr_offset_db,
        )
    )

    use_ext_tsn = (gptp_jitter_us > 0) or (wired_xt_frames_per_cycle > 0)
    if use_ext_tsn:
        online_tsn_port: TSNEgressPort = PerCycleJitterCrossTrafficTSNPort(
            tsn=cfg.tsn,
            gated=True,
            split=split,
            episode_id=episode_id,
            gptp_jitter_us=gptp_jitter_us,
            wired_prio_above_wireless=wired_prio_above_wireless,
        )
    else:
        online_tsn_port = TSNEgressPort(tsn=cfg.tsn, gated=True)

    wired_xt_pkts: Deque[EgressPacket] = deque()
    all_wired_xt_pkts: List[EgressPacket] = []
    if wired_xt_frames_per_cycle > 0:
        xt = generate_wired_cross_traffic_packets(
            split, episode_id, cfg, wired_xt_frames_per_cycle, wired_xt_wire_bytes
        )
        xt.sort(key=lambda p: (p.ready_ns, p.msg.msg_id))
        wired_xt_pkts = deque(xt)
        all_wired_xt_pkts = list(xt)

    ledger = HeteroVQLedger(cfg)
    ue_buffers = [_PrivateUEBuffer(u, cfg.drop_expired_at_ue) for u in range(cfg.num_ues)]
    future_msgs: Deque[AppMessage] = deque(messages)
    pending_reports: List[_PendingRadioReport] = []
    all_egress_packets: List[EgressPacket] = []
    deferred_nwtt: List[Tuple[int, EgressPacket]] = []
    pending_ready_packets: List[EgressPacket] = []

    costs: Counter[str] = Counter(
        {
            "input_ip_bytes": sum(m.radio_bytes for m in messages),
            "acked_ip_bytes": 0,
            "expired_ip_bytes": 0,
            "harq_failed_ip_bytes": 0,
            "unsent_ip_bytes": 0,
            "allocated_prbs": 0,
            "available_prbs": total_batches * 2 * cfg.channel.prbs_per_slot,
            "grants": 0,
            "u0_grants": 0,
            "u1_grants": 0,
            "cce_used": 0,
            "retx_grants": 0,
            "harq_nacks": 0,
            "empty_grants": 0,
            "padding_tbs_bytes": 0,
            "contention_batches": 0,
        }
    )
    trace_hasher = hashlib.sha256()

    def release_arrivals_up_to(now_ns: int) -> None:
        while future_msgs and future_msgs[0].born_ns <= now_ns:
            m = future_msgs.popleft()
            ue_buffers[m.ue].enqueue(m)

    def flush_settled_nwtt_before(cut_ns: int) -> None:
        kept: List[Tuple[int, EgressPacket]] = []
        for end_ns, pkt in deferred_nwtt:
            if end_ns < cut_ns:
                if pkt.msg.ue >= 0:
                    ledger.ues[pkt.msg.ue].observe_nwtt_egress(
                        seq_in_ue=pkt.msg.seq_in_ue,
                        num_packets=pkt.msg.num_packets,
                        egress_end_ns=end_ns,
                        due_ns=pkt.msg.due_ns,
                    )
            else:
                kept.append((end_ns, pkt))
        deferred_nwtt.clear()
        deferred_nwtt.extend(kept)

    def deliver_public_events_before(cut_ns: int) -> None:
        still_pending: List[_PendingRadioReport] = []
        due_now: List[_PendingRadioReport] = []
        for rep in pending_reports:
            if rep.pub_ns < cut_ns:
                due_now.append(rep)
            else:
                still_pending.append(rep)
        pending_reports.clear()
        pending_reports.extend(still_pending)
        due_now.sort(key=lambda r: (r.pub_ns, 0 if r.kind != "sr" else 1, r.ue, r.serial))
        for rep in due_now:
            st = ledger.ues[rep.ue]
            if rep.kind == "sr":
                st.observe_sr(rep.pub_ns, rep.sample_ns, rep.serial)
            elif rep.kind == "ack":
                st.observe_ack(rep.pub_ns, rep.sample_ns, rep.serial, rep.bsr_idx, rep.delivered_bytes)
            elif rep.kind == "nack":
                st.observe_nack(rep.pub_ns, rep.sample_ns, rep.serial, rep.failed_cap_bytes)

        newly_done = online_tsn_port.advance(start_strict_before_ns=cut_ns)
        for end_ns, pkt in newly_done:
            if pkt.msg.ue < 0:
                continue  # exogenous wired cross-traffic does not update wireless UE ledger
            if end_ns < cut_ns:
                ledger.ues[pkt.msg.ue].observe_nwtt_egress(
                    seq_in_ue=pkt.msg.seq_in_ue,
                    num_packets=pkt.msg.num_packets,
                    egress_end_ns=end_ns,
                    due_ns=pkt.msg.due_ns,
                )
            else:
                deferred_nwtt.append((end_ns, pkt))

    window_trace: List[dict] = []
    cal_ref = getattr(policy, "calibrator", None)
    win_b_hat: List[float] = []
    win_b_th: List[float] = []
    win_rtt: List[float] = []
    win_vt: List[float] = []
    win_rh: List[int] = []

    for batch in range(total_batches):
        base_ns = batch * PERIOD_NS
        cut_ns = base_ns + DECISION_OFFSET_NS

        still_waiting_pkt: List[EgressPacket] = []
        arrived_pkts: List[EgressPacket] = []
        for pkt in pending_ready_packets:
            if pkt.ready_ns < cut_ns:
                arrived_pkts.append(pkt)
            else:
                still_waiting_pkt.append(pkt)
        pending_ready_packets = still_waiting_pkt
        while wired_xt_pkts and wired_xt_pkts[0].ready_ns < cut_ns:
            arrived_pkts.append(wired_xt_pkts.popleft())
        if arrived_pkts:
            online_tsn_port.enqueue(arrived_pkts)

        flush_settled_nwtt_before(cut_ns)
        deliver_public_events_before(cut_ns)
        flush_settled_nwtt_before(cut_ns)
        ledger.sync_all(cut_ns)

        elig = ledger.eligible_ues(batch, set())
        if len(elig) > cfg.channel.max_grants_per_batch or sum(
            channel.min_width_for_bytes(channel.public_mcs(u, batch), ledger.ues[u].estimate()[0], cfg.channel.prbs_per_slot)
            for u in elig
        ) > 2 * cfg.channel.prbs_per_slot:
            costs["contention_batches"] += 1

        raw_plan = policy.select_grants(batch, cut_ns, ledger, channel, cfg)

        if record_window_trace and batch < cfg.source_batches:
            if cal_ref is not None and hasattr(cal_ref, "last_b_hat"):
                win_b_hat.append(float(cal_ref.last_b_hat))
                win_b_th.append(float(cal_ref.last_b_thresh))
                win_rtt.append(float(cal_ref._obs_fb_rtt_ms))
                win_vt.append(float(cal_ref.last_v_t))
                win_rh.append(int(cal_ref.last_r_hard_plc_max))
            if (batch + 1) % trace_window_batches == 0:
                window_trace.append(
                    {
                        "t_end_s": round(((batch + 1) * PERIOD_NS) / 1e9, 3),
                        "b_hat": round(sum(win_b_hat) / len(win_b_hat), 5) if win_b_hat else 0.0,
                        "b_thresh": round(sum(win_b_th) / len(win_b_th), 5) if win_b_th else 0.0,
                        "obs_rtt_ms": round(sum(win_rtt) / len(win_rtt), 3) if win_rtt else 0.0,
                        "v_t": round(sum(win_vt) / len(win_vt), 4) if win_vt else 4.0,
                        "r_hard_plc": round(sum(win_rh) / len(win_rh), 3) if win_rh else 2.0,
                    }
                )
                win_b_hat.clear()
                win_b_th.clear()
                win_rtt.clear()
                win_vt.clear()
                win_rh.clear()

        fb_delay_ns = feedback_delay_fn(batch) if feedback_delay_fn is not None else cfg.channel.feedback_delay_ns

        slot_grants_used = [0, 0]
        slot_free_prbs = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        scheduled_ues: set[int] = set()
        committed_slots: List[List[Tuple[int, int, int, int]]] = [[], []]

        for ue, pos in raw_plan:
            if len(scheduled_ues) >= cfg.channel.max_grants_per_batch:
                break
            if pos not in (0, 1) or not (0 <= ue < cfg.num_ues):
                continue
            if ue in scheduled_ues:
                continue
            if slot_grants_used[pos] >= cfg.channel.max_grants_per_slot:
                continue
            if slot_free_prbs[pos] <= 0:
                continue
            est_b, _ = ledger.ues[ue].estimate()
            if est_b <= 0:
                continue
            pub_m = channel.public_mcs(ue, batch)
            w = channel.min_width_for_bytes(pub_m, est_b, slot_free_prbs[pos])
            if w <= 0:
                continue
            cap_b = channel.width_table(pub_m)[w]
            if cap_b <= 0:
                continue

            slot_start = base_ns + SLOT_OFFSETS_NS[pos]
            fb_pub = slot_start + SLOT_NS + fb_delay_ns
            serial, is_retx = ledger.ues[ue].commit_grant(slot_start, cap_b, fb_pub)

            slot_grants_used[pos] += 1
            slot_free_prbs[pos] -= w
            scheduled_ues.add(ue)
            committed_slots[pos].append((ue, w, cap_b, serial))

            costs["grants"] += 1
            costs["cce_used"] += 4
            costs["allocated_prbs"] += w
            costs["u0_grants" if pos == 0 else "u1_grants"] += 1
            if is_retx:
                costs["retx_grants"] += 1
            trace_hasher.update(f"{batch}:{pos}:{ue}:{w}:{cap_b};".encode("ascii"))

        for u in elig:
            if u not in scheduled_ues:
                ledger.ues[u].record_batch_deferral()

        for pos in (0, 1):
            slot_start = base_ns + SLOT_OFFSETS_NS[pos]
            slot_end = slot_start + SLOT_NS
            ready_ns = slot_end + DECODE_FORWARD_NS
            fb_pub_ns = slot_end + fb_delay_ns
            release_arrivals_up_to(slot_start)

            if pos == 1:
                for u in range(cfg.num_ues):
                    ue_buffers[u].expire_unsent(slot_start)
                    if u not in scheduled_ues and ue_buffers[u].buffer_bytes() > 0:
                        pending_reports.append(
                            _PendingRadioReport(
                                pub_ns=slot_end,
                                kind="sr",
                                ue=u,
                                sample_ns=slot_start,
                                serial=ledger.ues[u].issued,
                            )
                        )

            for ue, w, cap_b, serial in committed_slots[pos]:
                attempt, segs, used_b, b_idx = ue_buffers[ue].build_tb(slot_start, cap_b)
                if used_b == 0:
                    costs["empty_grants"] += 1
                costs["padding_tbs_bytes"] += max(0, cap_b - used_b)

                ok = True if used_b == 0 else channel.decode_succeeds(ue, batch, pos, attempt)
                egress_pkts, gave_up = ue_buffers[ue].settle_tb(ok, attempt, segs, ready_ns)
                if ok:
                    pending_ready_packets.extend(egress_pkts)
                    all_egress_packets.extend(egress_pkts)
                    pending_reports.append(
                        _PendingRadioReport(
                            pub_ns=fb_pub_ns,
                            kind="ack",
                            ue=ue,
                            sample_ns=slot_start,
                            serial=serial,
                            bsr_idx=b_idx,
                            delivered_bytes=used_b,
                        )
                    )
                else:
                    costs["harq_nacks"] += 1
                    pending_reports.append(
                        _PendingRadioReport(
                            pub_ns=fb_pub_ns,
                            kind="nack",
                            ue=ue,
                            sample_ns=slot_start,
                            serial=serial,
                            failed_cap_bytes=0 if gave_up else used_b,
                        )
                    )

    rem_pkts = list(pending_ready_packets) + list(wired_xt_pkts)
    if rem_pkts:
        online_tsn_port.enqueue(rem_pkts)
    online_tsn_port.advance(None)

    costs["acked_ip_bytes"] = sum(b.acked_ip_bytes for b in ue_buffers)
    costs["expired_ip_bytes"] = sum(b.expired_ip_bytes for b in ue_buffers)
    costs["harq_failed_ip_bytes"] = sum(b.harq_failed_ip_bytes for b in ue_buffers)
    costs["unsent_ip_bytes"] = sum(b.unsent_bytes() for b in ue_buffers) + sum(m.radio_bytes for m in future_msgs)
    conserved = (
        costs["acked_ip_bytes"] + costs["expired_ip_bytes"] + costs["harq_failed_ip_bytes"] + costs["unsent_ip_bytes"]
    )
    assert conserved == costs["input_ip_bytes"], f"Byte conservation violated: {conserved} != {costs['input_ip_bytes']}"

    # Independent batch verification port (exact same per-cycle jitter + cross-traffic)
    if use_ext_tsn:
        ends_gated = online_tsn_port.ends
        if verify_batch_tsn:
            verify_g = PerCycleJitterCrossTrafficTSNPort(
                cfg.tsn, True, split, episode_id, gptp_jitter_us, wired_prio_above_wireless
            )
            combined = list(all_egress_packets) + all_wired_xt_pkts
            verify_g.enqueue(combined)
            verify_g.advance(None)
            assert verify_g.ends == online_tsn_port.ends, "Online vs batch TSN port timestamps diverged!"
        ends_open = ends_gated
    else:
        verify_g = TSNEgressPort(cfg.tsn, gated=True)
        verify_o = TSNEgressPort(cfg.tsn, gated=False)
        verify_g.enqueue(all_egress_packets)
        verify_g.advance(None)
        verify_o.enqueue(all_egress_packets)
        verify_o.advance(None)
        ends_gated = verify_g.ends
        ends_open = verify_o.ends
        assert ends_gated == online_tsn_port.ends, "Online vs batch TSN port timestamps diverged!"

    class_total: Counter[str] = Counter()
    class_timely: Counter[str] = Counter()
    ue_total = [0] * cfg.num_ues
    ue_timely = [0] * cfg.num_ues
    timely_gated = 0
    timely_open = 0
    gate_flips = 0
    delays_completed_ms: List[float] = []
    plc_comp: List[float] = []
    asy_comp: List[float] = []
    n_dropped_all = 0
    n_dropped_plc = 0
    n_dropped_asy = 0
    completed_msgs = 0

    for m in messages:
        class_total[m.class_name] += 1
        ue_total[m.ue] += 1
        g_times = [ends_gated.get((m.msg_id, pi)) for pi in range(m.num_packets)]
        o_times = [ends_open.get((m.msg_id, pi)) for pi in range(m.num_packets)]
        all_done = all(t is not None for t in g_times)
        ok_g = all_done and max(g_times) <= m.due_ns  # type: ignore[arg-type]
        ok_o = all(t is not None for t in o_times) and max(o_times) <= m.due_ns  # type: ignore[arg-type]
        if all_done:
            completed_msgs += 1
            d_ms = (max(g_times) - m.born_ns) / 1_000_000.0  # type: ignore[operator]
            delays_completed_ms.append(d_ms)
            if m.class_name == "motion_plc":
                plc_comp.append(d_ms)
            elif m.class_name == "async_event":
                asy_comp.append(d_ms)
        else:
            n_dropped_all += 1
            if m.class_name == "motion_plc":
                n_dropped_plc += 1
            elif m.class_name == "async_event":
                n_dropped_asy += 1

        if ok_g:
            timely_gated += 1
            class_timely[m.class_name] += 1
            ue_timely[m.ue] += 1
        if ok_o:
            timely_open += 1
        if ok_g != ok_o:
            gate_flips += 1

    # Right-censored survival-analysis delay (dropped/uncompleted msgs strictly worse than any finite delivery,
    # capped at max(100.0 ms, max_completed_ms) so dropping slow packets NEVER lowers P99!).
    c_cap_all = max(100.0, max(delays_completed_ms) if delays_completed_ms else 100.0)
    c_cap_plc = max(100.0, max(plc_comp) if plc_comp else 100.0)
    c_cap_asy = max(100.0, max(asy_comp) if asy_comp else 100.0)
    delays_censored_ms = list(delays_completed_ms) + [c_cap_all] * n_dropped_all
    plc_cens = list(plc_comp) + [c_cap_plc] * n_dropped_plc
    asy_cens = list(asy_comp) + [c_cap_asy] * n_dropped_asy

    total_m = max(1, len(messages))
    ue_rates = tuple((ue_timely[u] / float(ue_total[u])) if ue_total[u] > 0 else 1.0 for u in range(cfg.num_ues))
    class_rates: Dict[str, float] = {}
    class_worst_ue: Dict[str, float] = {}
    sla_shortfall = 0.0
    all_slas_met = True
    for spec in cfg.classes:
        tot = class_total[spec.name]
        class_rates[spec.name] = (class_timely[spec.name] / float(tot)) if tot > 0 else 1.0
        u_r = [ue_rates[u] for u in spec.ue_ids if ue_total[u] > 0]
        class_worst_ue[spec.name] = min(u_r) if u_r else 1.0
        if spec.is_protected_sla:
            for u in spec.ue_ids:
                if ue_total[u] > 0:
                    gap = max(0.0, spec.sla_target_timely - ue_rates[u])
                    if gap > 1e-9:
                        all_slas_met = False
                        sla_shortfall += gap

    delays_completed_ms.sort()
    delays_censored_ms.sort()
    plc_comp.sort()
    plc_cens.sort()
    asy_comp.sort()
    asy_cens.sort()
    mean_d = (sum(delays_completed_ms) / len(delays_completed_ms)) if delays_completed_ms else 0.0
    p99_d = _percentile(delays_completed_ms, 0.99)
    mean_c = (sum(delays_censored_ms) / len(delays_censored_ms)) if delays_censored_ms else 0.0
    p99_c = _percentile(delays_censored_ms, 0.99)

    base_res = EpisodeResult(
        policy_name=policy.name,
        split=split,
        episode_id=episode_id,
        decision_trace_sha256=trace_hasher.hexdigest(),
        total_messages=len(messages),
        timely_messages_gated=timely_gated,
        timely_messages_open_port=timely_open,
        tsn_gate_flips=gate_flips,
        overall_timely_rate=timely_gated / float(total_m),
        open_port_timely_rate=timely_open / float(total_m),
        class_total=dict(class_total),
        class_timely=dict(class_timely),
        class_timely_rate=class_rates,
        class_worst_ue_rate=class_worst_ue,
        ue_timely_rate=ue_rates,
        sla_shortfall_sum=sla_shortfall,
        all_protected_slas_met=all_slas_met,
        mean_e2e_delay_ms=mean_d,
        p99_e2e_delay_ms=p99_d,
        prb_utilization=costs["allocated_prbs"] / float(max(1, costs["available_prbs"])),
        grant_utilization=costs["grants"] / float(max(1, total_batches * cfg.channel.max_grants_per_batch)),
        costs=dict(costs),
    )

    # Also compute per-window timely rates over the 3 phases [0..1.5s], [1.5..3.5s], [3.5..5.0s] if trace enabled
    if record_window_trace and window_trace:
        w_ns = trace_window_batches * PERIOD_NS
        for idx_w, row in enumerate(window_trace):
            t0_ns = idx_w * w_ns
            t1_ns = (idx_w + 1) * w_ns
            for cname in ("motion_plc", "vision_sensor", "async_event"):
                ms_w = [m for m in messages if m.class_name == cname and t0_ns <= m.born_ns < t1_ns]
                if ms_w:
                    ok_cnt = sum(
                        1
                        for m in ms_w
                        if all(ends_gated.get((m.msg_id, pi)) is not None for pi in range(m.num_packets))
                        and max(ends_gated[(m.msg_id, pi)] for pi in range(m.num_packets)) <= m.due_ns
                    )
                    row[f"{cname}_rate"] = round(ok_cnt / float(len(ms_w)), 4)
                else:
                    row[f"{cname}_rate"] = 1.0

    return ExtendedEpisodeResult(
        base=base_res,
        completed_msg_frac=completed_msgs / float(total_m),
        p99_e2e_delay_censored_ms=p99_c,
        mean_e2e_delay_censored_ms=mean_c,
        plc_p99_completed_ms=_percentile(plc_comp, 0.99),
        plc_p99_censored_ms=_percentile(plc_cens, 0.99),
        async_p99_completed_ms=_percentile(asy_comp, 0.99),
        async_p99_censored_ms=_percentile(asy_cens, 0.99),
        wired_xt_frames_sent=len(all_wired_xt_pkts),
        window_trace=tuple(window_trace),
    )


# ---------------------------------------------------------------------------
# 3. Bidirectional Shock-and-Recovery Channels & Pure SLA Tightening
# ---------------------------------------------------------------------------

class BidirectionalBLERChannel(InFCorrelatedChannel):
    """Non-stationary BLER shock-and-recovery channel:
    `base_bler` on `[0, onset_batch)`, jumps to `shock_bler` on `[onset_batch, recover_batch)`,
    and recovers back to `base_bler` on `[recover_batch, total_batches)`.
    """

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg,
        base_bler: float = 0.10,
        shock_bler: float = 0.25,
        onset_batch: int = 300,
        recover_batch: int = 700,
        sinr_offset_db: float = 0.0,
    ):
        super().__init__(split, episode_id, num_ues, total_batches, cfg, sinr_offset_db)
        self.base_bler = float(base_bler)
        self.shock_bler = float(shock_bler)
        self.onset_batch = int(onset_batch)
        self.recover_batch = int(recover_batch)

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        act_m = self.actual_mcs(ue, batch)
        mismatch_mult = 1.6 if act_m < pub_m else (0.85 if act_m > pub_m else 1.0)
        in_shock = self.onset_batch <= batch < self.recover_batch
        b_now = self.shock_bler if in_shock else self.base_bler
        base_bler = min(0.55, b_now * mismatch_mult)
        bler = base_bler if attempt <= 1 else base_bler * (self.cfg.bler_retx_factor ** (attempt - 1))
        u = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt)
        return u >= bler


def rtt_shock_recovery_delay_fn(
    onset_batch: int = 300,
    recover_batch: int = 700,
    normal_delay_ms: float = 0.5,
    shock_delay_ms: float = 5.5,
) -> Callable[[int], int]:
    """Return batch-indexed HARQ feedback delay (ns): `0.5 ms (nominal) -> 5.5 ms (+5 ms shock [1.5..3.5 s]) -> 0.5 ms [3.5..5.0 s]`."""
    n_ns = int(round(normal_delay_ms * MS))
    s_ns = int(round(shock_delay_ms * MS))
    return lambda b: s_ns if (onset_batch <= b < recover_batch) else n_ns


class OLLAInspiredChannel(InFCorrelatedChannel):
    """OLLA-inspired closed-loop link adaptation abstraction under mid-episode interference shock.

    At `shock_batch` (`t = 2.5 s`), effective SINR drops by `sinr_drop_db` and uncompensated BLER
    rises to `shock_bler`. Per-UE closed-loop offset updates causally on Attempt-1 CRC ACK/NACK
    (`delta_down = 0.8 dB`, `delta_up = delta_down * b_target / (1 - b_target)`), adapting public MCS
    downward without modifying any physical MIMO/OFDM subband fading model.
    """

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg,
        shock_batch: int = 500,
        sinr_drop_db: float = -3.0,
        shock_bler: float = 0.22,
        b_target: float = 0.10,
        delta_down_db: float = 0.8,
    ):
        self.shock_batch = int(shock_batch)
        self.sinr_drop_db = float(sinr_drop_db)
        self.shock_bler = float(shock_bler)
        self.b_target = float(b_target)
        self.delta_down_db = float(delta_down_db)
        self.delta_up_db = self.delta_down_db * (self.b_target / max(1e-6, 1.0 - self.b_target))
        self._olla_offset_db: List[float] = [0.0] * num_ues
        self._sinr_trace_db: List[List[float]] = []
        super().__init__(split, episode_id, num_ues, total_batches, cfg, 0.0)
        rho = cfg.temporal_rho
        inn = math.sqrt(max(0.0, 1.0 - rho * rho))
        for ue in range(num_ues):
            mean_s = self.ue_mean_sinr_db_list[ue]
            z = keyed_normal(self.ns_tag, episode_id, "z0", ue)
            s_row: List[float] = []
            for b in range(total_batches + 2):
                s_db = mean_s + 4.2 * z + (self.sinr_drop_db if b >= self.shock_batch else 0.0)
                s_row.append(s_db)
                eps = keyed_normal(self.ns_tag, episode_id, "innovation", ue, b)
                z = rho * z + inn * eps
            self._sinr_trace_db.append(s_row)

    def public_mcs(self, ue: int, batch: int) -> int:
        b_lag = max(0, batch - 1)
        s_eff = self._sinr_trace_db[ue][b_lag] + self._olla_offset_db[ue]
        return self._sinr_to_mcs(s_eff)

    def actual_mcs(self, ue: int, batch: int) -> int:
        b_idx = min(batch, len(self._sinr_trace_db[ue]) - 1)
        return self._sinr_to_mcs(self._sinr_trace_db[ue][b_idx])

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        act_m = self.actual_mcs(ue, batch)
        b_base = self.cfg.bler_init if batch < self.shock_batch else self.shock_bler
        if pub_m < act_m:
            mult = max(0.45, 0.85 ** (act_m - pub_m))
        elif pub_m > act_m:
            mult = min(2.4, 1.55 ** (pub_m - act_m))
        else:
            mult = 1.0
        base_bler = min(0.55, b_base * mult)
        bler = base_bler if attempt <= 1 else base_bler * (self.cfg.bler_retx_factor ** (attempt - 1))
        u = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt)
        ok = u >= bler
        if attempt == 1:
            if ok:
                self._olla_offset_db[ue] = min(2.0, self._olla_offset_db[ue] + self.delta_up_db)
            else:
                self._olla_offset_db[ue] = max(-6.0, self._olla_offset_db[ue] - self.delta_down_db)
        return ok


def make_pure_sla_tighten_cfg(base_cfg: Optional[CellConfig] = None) -> CellConfig:
    """Pure SLA tightening OOD regime (`PLC >= 99%, Vision >= 95%, SINR offset = 0.0 dB`).

    Decouples stricter SLA targets from the `-1.5 dB` SINR drop bundled into `ood_sla_tighten`.
    """
    base = make_v4_cell_config() if base_cfg is None else base_cfg
    new_classes = tuple(
        replace(
            c,
            sla_target_timely=(
                0.99 if c.name == "motion_plc" else (0.95 if c.name == "vision_sensor" else c.sla_target_timely)
            ),
        )
        for c in base.classes
    )
    return CellConfig(base.episode_duration_ns, base.drain_duration_ns, new_classes, base.channel, base.tsn, base.drop_expired_at_ue)


# ---------------------------------------------------------------------------
# 4. Published-Style Joint Periodic-Reservation + Residual Aperiodic Baseline
# ---------------------------------------------------------------------------

class JointWindowReservationRule:
    """Literature-style joint periodic window reservation + residual aperiodic packing baseline
    (inspired by 3GPP TSCAI periodic reservation & Becker-style TSN-5G deterministic/aperiodic co-scheduling).

    Strictly causal, zero virtual queues, zero RL:
    1. Stage 1 (Periodic Window Reservation): Identifies all active eligible periodic protected UEs
       whose remaining slack requires immediate or next-TSN-cycle service (or HARQ retry protection),
       reserving `U0` first for `needs_u0` / tight-deadline PLC flows and `U1` for remaining periodic flows.
    2. Stage 2 (Residual Capacity Packing): Allocates remaining grant slots and residual PRBs to
       non-safety-critical `async_event` UEs maximizing channel-efficiency / urgency / PRB-packing ratio
       while pruning uncompletable dying frames.
    """

    def __init__(self, name: str = "joint_window_reserve", reserve_slack_ms: float = 14.5):
        self.name = name
        self.reserve_slack_ms = float(reserve_slack_ms)

    def reset(self, cfg: CellConfig) -> None:
        pass

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        urgent_prot: List[Tuple[int, int, float, int, bool, bool]] = []
        deferred_prot: List[Tuple[int, float, int, bool]] = []
        async_cands: List[Tuple[float, int, float]] = []

        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            m_now = channel.public_mcs(u, batch)
            cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
            fin_full = cap_full >= est_b
            if st.spec.is_protected_sla and st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                if uncomp:
                    continue
                is_retx = st.retry_debt_bytes > 0
                is_plc = st.spec.name == "motion_plc"
                # Reserve if urgent (needs U0, HARQ retry, within reserve_slack_ms, or multi-TB vision needing head start)
                if needs_u0 or is_retx or rem_ms <= self.reserve_slack_ms or (not fin_full and rem_ms <= 25.0):
                    prio = 0 if (needs_u0 or (is_plc and is_retx)) else (1 if is_plc else 2)
                    urgent_prot.append((prio, 0 if is_retx else 1, rem_ms, u, needs_u0, fin_full))
                else:
                    deferred_prot.append((0 if is_plc else 1, rem_ms, u, fin_full))
            else:
                if rem_ms < 4.65 and fin_full:
                    continue
                w_min = max(1, channel.min_width_for_bytes(m_now, est_b, cfg.channel.prbs_per_slot))
                eff = channel.width_table(m_now)[10] / 250.0
                # Residual packing score: high channel efficiency, urgent feasible deadline, compact PRB footprint
                sc = (eff ** 0.75) * (15.0 / max(4.0, rem_ms)) / ((w_min / 14.0) ** 0.40)
                async_cands.append((-sc, u, rem_ms))

        urgent_prot.sort()
        deferred_prot.sort()
        async_cands.sort()

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        def try_place(u: int, pref_slots: Tuple[int, ...]) -> bool:
            if u in used or len(chosen) >= cfg.channel.max_grants_per_batch:
                return False
            est_b, _ = ledger.ues[u].estimate()
            m_now = channel.public_mcs(u, batch)
            for pos in pref_slots:
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                if w <= 0 or channel.width_table(m_now)[w] <= 0:
                    continue
                chosen.append((u, pos))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w
                return True
            return False

        # Stage 1: Reserve slots for urgent periodic protected UEs
        for _, _, _, u, needs_u0, fin_full in urgent_prot:
            prefs = (0,) if needs_u0 else ((0, 1) if fin_full else (1, 0))
            try_place(u, prefs)

        # Stage 2: Pack aperiodic async events into residual slots & PRBs
        for _, u, rem_ms in async_cands:
            prefs = (0, 1) if rem_ms <= 10.5 else (1, 0)
            try_place(u, prefs)

        # Stage 3: Fill any still-unused slots with deferred periodic UEs (opportunistic early service)
        for _, _, u, fin_full in deferred_prot:
            try_place(u, (0, 1) if fin_full else (1, 0))

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


# ---------------------------------------------------------------------------
# 5. Statistically Exact Bootstrap Utilities (Fixes Red-Team C5 & F10)
# ---------------------------------------------------------------------------

def format_boot_p(p_val: float, n_boot: int = 4000) -> str:
    """Never report `p = 0.00000` for finite bootstrap `B`; report `< 1/B` (`< 2.5e-4` at B=4000)."""
    if p_val <= 0.0:
        return f"< {1.0 / float(n_boot):.1e}"
    if p_val < 1e-3:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def paired_episode_bootstrap(
    ep_vals_a: Sequence[float],
    ep_vals_b: Sequence[float],
    n_boot: int = 4000,
    seed: int = 20261126,
) -> dict:
    """Exact 1-level paired episode bootstrap for comparing two deterministic policies (zero seed replication)."""
    n_eps = len(ep_vals_a)
    assert len(ep_vals_b) == n_eps and n_eps > 0
    diffs = [float(a) - float(b) for a, b in zip(ep_vals_a, ep_vals_b)]
    obs_mean = sum(diffs) / float(n_eps)
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        tot = sum(diffs[rng.randrange(n_eps)] for _ in range(n_eps))
        boots.append(tot / float(n_eps))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le0 = sum(1 for v in boots if v <= 0.0) / float(n_boot)
    p_ge0 = sum(1 for v in boots if v >= 0.0) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "mode": "paired_episode_det_vs_det",
        "n_seeds_a": 1,
        "n_seeds_b": 1,
        "n_episodes": n_eps,
        "n_boot": n_boot,
        "mean_diff": round(obs_mean, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "boot_p_two_sided": round(p_two, 6),
        "boot_p_str": format_boot_p(p_two, n_boot),
    }


def rl_vs_deterministic_bootstrap(
    rl_seed_ep: Sequence[Sequence[float]],
    det_ep: Sequence[float],
    n_boot: int = 4000,
    seed: int = 20261126,
) -> dict:
    """Proper RL-vs-deterministic bootstrap WITHOUT replicating the deterministic rule as fake seeds.

    Resamples `S` RL training seeds (capturing RL seed variance) and `E` paired evaluation episodes
    (pairing `RL[s][e] - det[e]` cleanly), AND also reports the pure episode-level bootstrap on
    seed-averaged RL (`mean_s RL[s][e] - det[e]`) as a cross-check.
    """
    n_seeds = len(rl_seed_ep)
    n_eps = len(det_ep)
    assert n_seeds > 0 and all(len(row) == n_eps for row in rl_seed_ep)
    diff_mat = [[float(rl_seed_ep[s][e]) - float(det_ep[e]) for e in range(n_eps)] for s in range(n_seeds)]
    obs_mean = sum(sum(r) for r in diff_mat) / float(n_seeds * n_eps)

    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s_idx = [rng.randrange(n_seeds) for _ in range(n_seeds)]
        e_idx = [rng.randrange(n_eps) for _ in range(n_eps)]
        tot = 0.0
        for s in s_idx:
            row = diff_mat[s]
            for e in e_idx:
                tot += row[e]
        boots.append(tot / float(n_seeds * n_eps))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le0 = sum(1 for v in boots if v <= 0.0) / float(n_boot)
    p_ge0 = sum(1 for v in boots if v >= 0.0) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))

    # Cross-check: pure episode-level bootstrap on seed-averaged RL
    ep_avg_rl = [sum(rl_seed_ep[s][e] for s in range(n_seeds)) / float(n_seeds) for e in range(n_eps)]
    ep_only = paired_episode_bootstrap(ep_avg_rl, det_ep, n_boot=n_boot, seed=seed + 1)
    return {
        "mode": "rl_seeds_x_paired_episodes_vs_det",
        "n_seeds_a": n_seeds,
        "n_seeds_b": 1,
        "n_episodes": n_eps,
        "n_boot": n_boot,
        "mean_diff": round(obs_mean, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "boot_p_two_sided": round(p_two, 6),
        "boot_p_str": format_boot_p(p_two, n_boot),
        "ep_level_ci95": [ep_only["ci95_low"], ep_only["ci95_high"]],
        "ep_level_p_str": ep_only["boot_p_str"],
    }


def rl_vs_rl_hierarchical_bootstrap(
    arm_a_seed_ep: Sequence[Sequence[float]],
    arm_b_seed_ep: Sequence[Sequence[float]],
    n_boot: int = 4000,
    seed: int = 20261126,
) -> dict:
    """Two-level hierarchical paired bootstrap for two multi-seed RL arms with non-zero p formatting."""
    n_seeds = len(arm_a_seed_ep)
    n_eps = len(arm_a_seed_ep[0])
    assert len(arm_b_seed_ep) == n_seeds and all(len(r) == n_eps for r in arm_a_seed_ep) and all(len(r) == n_eps for r in arm_b_seed_ep)
    diff_mat = [[float(arm_a_seed_ep[s][e]) - float(arm_b_seed_ep[s][e]) for e in range(n_eps)] for s in range(n_seeds)]
    obs_mean = sum(sum(r) for r in diff_mat) / float(n_seeds * n_eps)
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s_idx = [rng.randrange(n_seeds) for _ in range(n_seeds)]
        e_idx = [rng.randrange(n_eps) for _ in range(n_eps)]
        tot = 0.0
        for s in s_idx:
            row = diff_mat[s]
            for e in e_idx:
                tot += row[e]
        boots.append(tot / float(n_seeds * n_eps))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le0 = sum(1 for v in boots if v <= 0.0) / float(n_boot)
    p_ge0 = sum(1 for v in boots if v >= 0.0) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "mode": "hierarchical_paired_rl_vs_rl",
        "n_seeds_a": n_seeds,
        "n_seeds_b": n_seeds,
        "n_episodes": n_eps,
        "n_boot": n_boot,
        "mean_diff": round(obs_mean, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "boot_p_two_sided": round(p_two, 6),
        "boot_p_str": format_boot_p(p_two, n_boot),
    }
