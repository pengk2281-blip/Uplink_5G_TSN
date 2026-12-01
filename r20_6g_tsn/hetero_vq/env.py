"""Strictly causal 6G-TSN heterogeneous mixed-uplink simulation environment."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
from typing import Deque, Dict, List, Optional, Protocol, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    MTU_PAYLOAD_BYTES,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    UDP_IPV4_BYTES,
)
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    EgressPacket,
    InFCorrelatedChannel,
    TSNEgressPort,
    generate_workload,
    simulate_tsn_port,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_index


GrantSpec = Tuple[int, int]  # (ue_id, slot_pos in {0, 1})


class HeteroPolicy(Protocol):
    name: str

    def reset(self, cfg: CellConfig) -> None:
        ...

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        ...


@dataclass
class _ActiveMessage:
    msg: AppMessage
    remaining_to_pull: int
    acked_bytes: int = 0


@dataclass
class _PendingHARQTB:
    attempt: int
    segments: List[Tuple[_ActiveMessage, int]]

    @property
    def payload_bytes(self) -> int:
        return sum(b for _, b in self.segments)


@dataclass
class _PendingRadioReport:
    pub_ns: int
    kind: str  # "sr" | "ack" | "nack"
    ue: int
    sample_ns: int
    serial: int
    bsr_idx: Optional[int] = None
    delivered_bytes: int = 0
    failed_cap_bytes: int = 0


class _PrivateUEBuffer:
    def __init__(self, ue: int, drop_expired_at_ue: bool):
        self.ue = ue
        self.drop_expired_at_ue = drop_expired_at_ue
        self.active: Deque[_ActiveMessage] = deque()
        self.harq_retx: Deque[_PendingHARQTB] = deque()
        self.expired_ip_bytes: int = 0
        self.acked_ip_bytes: int = 0
        self.harq_failed_ip_bytes: int = 0

    def enqueue(self, msg: AppMessage) -> None:
        self.active.append(_ActiveMessage(msg=msg, remaining_to_pull=msg.radio_bytes))

    def expire_unsent(self, now_ns: int) -> None:
        if not self.drop_expired_at_ue:
            return
        kept: Deque[_ActiveMessage] = deque()
        while self.active:
            am = self.active.popleft()
            if am.msg.due_ns <= now_ns and am.remaining_to_pull > 0:
                self.expired_ip_bytes += am.remaining_to_pull
                am.remaining_to_pull = 0
            if am.remaining_to_pull > 0 or am.acked_bytes > 0:
                # Keep only if still awaiting in-flight HARQ completion or unpulled bytes
                if am.remaining_to_pull > 0:
                    kept.append(am)
        self.active = kept

    def buffer_bytes(self) -> int:
        return sum(m.remaining_to_pull for m in self.active) + sum(
            tb.payload_bytes for tb in self.harq_retx
        )

    def unsent_bytes(self) -> int:
        return self.buffer_bytes()

    def build_tb(self, now_ns: int, cap_bytes: int) -> Tuple[int, List[Tuple[_ActiveMessage, int]], int, int]:
        """Build 1 PUSCH TB up to cap_bytes. Returns (attempt, segments, payload_bytes, bsr_idx)."""
        self.expire_unsent(now_ns)
        segments: List[Tuple[_ActiveMessage, int]] = []
        used = 0
        attempt = 1

        if self.harq_retx and cap_bytes > 0:
            old_tb = self.harq_retx.popleft()
            attempt = old_tb.attempt + 1
            leftover_segs: List[Tuple[_ActiveMessage, int]] = []
            for am, seg_b in old_tb.segments:
                if used < cap_bytes:
                    take = min(seg_b, cap_bytes - used)
                    segments.append((am, take))
                    used += take
                    if seg_b > take:
                        leftover_segs.append((am, seg_b - take))
                else:
                    leftover_segs.append((am, seg_b))
            if leftover_segs:
                self.harq_retx.appendleft(_PendingHARQTB(attempt=old_tb.attempt, segments=leftover_segs))
        else:
            while self.active and used < cap_bytes:
                head = self.active[0]
                if head.remaining_to_pull <= 0:
                    self.active.popleft()
                    continue
                take = min(head.remaining_to_pull, cap_bytes - used)
                head.remaining_to_pull -= take
                used += take
                segments.append((head, take))
                if head.remaining_to_pull == 0:
                    self.active.popleft()

        rem_after = self.buffer_bytes()
        b_idx = bsr_index(rem_after, 5)
        return attempt, segments, used, b_idx

    def settle_tb(
        self,
        succeeded: bool,
        attempt: int,
        segments: List[Tuple[_ActiveMessage, int]],
        ready_ns: int,
        max_harq_attempts: int = 4,
    ) -> Tuple[List[EgressPacket], bool]:
        """Settle CRC outcome. Returns (completed_egress_packets, gave_up_harq)."""
        if not segments:
            return [], False
        if succeeded:
            egress: List[EgressPacket] = []
            for am, seg_b in segments:
                am.acked_bytes += seg_b
                self.acked_ip_bytes += seg_b
                if am.acked_bytes == am.msg.radio_bytes:
                    rem_app = am.msg.app_bytes
                    for pkt_i in range(am.msg.num_packets):
                        chunk = min(MTU_PAYLOAD_BYTES, rem_app)
                        rem_app -= chunk
                        egress.append(
                            EgressPacket(
                                msg=am.msg,
                                pkt_idx=pkt_i,
                                payload_bytes=chunk,
                                ready_ns=ready_ns,
                            )
                        )
            return egress, False

        if attempt < max_harq_attempts:
            self.harq_retx.appendleft(_PendingHARQTB(attempt=attempt, segments=segments))
            return [], False

        for _, seg_b in segments:
            self.harq_failed_ip_bytes += seg_b
        return [], True


@dataclass(frozen=True)
class EpisodeResult:
    policy_name: str
    split: str
    episode_id: int
    decision_trace_sha256: str
    total_messages: int
    timely_messages_gated: int
    timely_messages_open_port: int
    tsn_gate_flips: int
    overall_timely_rate: float
    open_port_timely_rate: float
    class_total: Dict[str, int]
    class_timely: Dict[str, int]
    class_timely_rate: Dict[str, float]
    class_worst_ue_rate: Dict[str, float]
    ue_timely_rate: Tuple[float, ...]
    sla_shortfall_sum: float
    all_protected_slas_met: bool
    mean_e2e_delay_ms: float
    p99_e2e_delay_ms: float
    prb_utilization: float
    grant_utilization: float
    costs: Dict[str, int]

    def to_dict(self) -> dict:
        return {
            "policy_name": self.policy_name,
            "split": self.split,
            "episode_id": self.episode_id,
            "decision_trace_sha256": self.decision_trace_sha256,
            "total_messages": self.total_messages,
            "timely_messages_gated": self.timely_messages_gated,
            "timely_messages_open_port": self.timely_messages_open_port,
            "tsn_gate_flips": self.tsn_gate_flips,
            "overall_timely_rate": self.overall_timely_rate,
            "open_port_timely_rate": self.open_port_timely_rate,
            "class_total": dict(self.class_total),
            "class_timely": dict(self.class_timely),
            "class_timely_rate": dict(self.class_timely_rate),
            "class_worst_ue_rate": dict(self.class_worst_ue_rate),
            "ue_timely_rate": list(self.ue_timely_rate),
            "sla_shortfall_sum": self.sla_shortfall_sum,
            "all_protected_slas_met": self.all_protected_slas_met,
            "mean_e2e_delay_ms": self.mean_e2e_delay_ms,
            "p99_e2e_delay_ms": self.p99_e2e_delay_ms,
            "prb_utilization": self.prb_utilization,
            "grant_utilization": self.grant_utilization,
            "costs": dict(self.costs),
        }


def run_episode(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    policy: HeteroPolicy,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    custom_messages: Optional[Sequence[AppMessage]] = None,
    custom_channel: Optional[InFCorrelatedChannel] = None,
    max_batches: Optional[int] = None,
) -> EpisodeResult:
    """Execute one strictly-causal 6G-TSN heterogeneous episode with exact conservation checks."""
    seed_cfg.verify_access(split, episode_id, allow_cert=allow_cert)
    policy.reset(cfg)

    messages = (
        list(custom_messages)
        if custom_messages is not None
        else generate_workload(split=split, episode_id=episode_id, cfg=cfg)
    )
    total_batches = cfg.total_batches if max_batches is None else min(cfg.total_batches, max_batches)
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

    ledger = HeteroVQLedger(cfg)
    ue_buffers = [_PrivateUEBuffer(u, cfg.drop_expired_at_ue) for u in range(cfg.num_ues)]
    future_msgs: Deque[AppMessage] = deque(messages)
    pending_reports: List[_PendingRadioReport] = []
    all_egress_packets: List[EgressPacket] = []
    online_tsn_port = TSNEgressPort(tsn=cfg.tsn, gated=True)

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

    def deliver_public_events_before(cut_ns: int) -> None:
        # 1. Deliver radio SR / ACK / NACK reports strictly with pub_ns < cut_ns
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
                st.observe_ack(
                    rep.pub_ns,
                    rep.sample_ns,
                    rep.serial,
                    rep.bsr_idx,
                    rep.delivered_bytes,
                )
            elif rep.kind == "nack":
                st.observe_nack(rep.pub_ns, rep.sample_ns, rep.serial, rep.failed_cap_bytes)

        # 2. Advance co-located NW-TT TSN port for frames that arrived strictly before cut_ns
        #    and whose transmission starts strictly before cut_ns.
        newly_done = online_tsn_port.advance(start_strict_before_ns=cut_ns)
        for end_ns, pkt in newly_done:
            if end_ns < cut_ns:
                ledger.ues[pkt.msg.ue].observe_nwtt_egress(
                    seq_in_ue=pkt.msg.seq_in_ue,
                    num_packets=pkt.msg.num_packets,
                    egress_end_ns=end_ns,
                    due_ns=pkt.msg.due_ns,
                )
            else:
                # Hold notification until cut_ns > end_ns? Even simpler: keep a small deferred list!
                deferred_nwtt.append((end_ns, pkt))

    deferred_nwtt: List[Tuple[int, EgressPacket]] = []

    def flush_settled_nwtt_before(cut_ns: int) -> None:
        kept: List[Tuple[int, EgressPacket]] = []
        for end_ns, pkt in deferred_nwtt:
            if end_ns < cut_ns:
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

    pending_ready_packets: List[EgressPacket] = []

    for batch in range(total_batches):
        base_ns = batch * PERIOD_NS
        cut_ns = base_ns + DECISION_OFFSET_NS

        # Enqueue packets into co-located NW-TT port ONLY if ready_ns < cut_ns
        still_waiting_pkt: List[EgressPacket] = []
        arrived_pkts: List[EgressPacket] = []
        for pkt in pending_ready_packets:
            if pkt.ready_ns < cut_ns:
                arrived_pkts.append(pkt)
            else:
                still_waiting_pkt.append(pkt)
        pending_ready_packets = still_waiting_pkt
        if arrived_pkts:
            online_tsn_port.enqueue(arrived_pkts)

        flush_settled_nwtt_before(cut_ns)
        deliver_public_events_before(cut_ns)
        flush_settled_nwtt_before(cut_ns)
        ledger.sync_all(cut_ns)

        elig = ledger.eligible_ues(batch, set())
        if len(elig) > cfg.channel.max_grants_per_batch or sum(
            channel.min_width_for_bytes(
                channel.public_mcs(u, batch),
                ledger.ues[u].estimate()[0],
                cfg.channel.prbs_per_slot,
            )
            for u in elig
        ) > 2 * cfg.channel.prbs_per_slot:
            costs["contention_batches"] += 1

        # Query policy strictly on causal public state
        raw_plan = policy.select_grants(batch, cut_ns, ledger, channel, cfg)

        # Enforce shared physical constraints & minimum-width PRB allocation
        slot_grants_used = [0, 0]
        slot_free_prbs = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        scheduled_ues: set[int] = set()
        committed_slots: List[List[Tuple[int, int, int, int]]] = [[], []]  # (ue, width, cap_B, serial)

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
            fb_pub = slot_start + SLOT_NS + cfg.channel.feedback_delay_ns
            serial, is_retx = ledger.ues[ue].commit_grant(slot_start, cap_b, fb_pub)

            slot_grants_used[pos] += 1
            slot_free_prbs[pos] -= w
            scheduled_ues.add(ue)
            committed_slots[pos].append((ue, w, cap_b, serial))

            costs["grants"] += 1
            costs["cce_used"] += 4
            costs["allocated_prbs"] += w
            if pos == 0:
                costs["u0_grants"] += 1
            else:
                costs["u1_grants"] += 1
            if is_retx:
                costs["retx_grants"] += 1

            trace_hasher.update(f"{batch}:{pos}:{ue}:{w}:{cap_b};".encode("ascii"))

        for u in elig:
            if u not in scheduled_ues:
                ledger.ues[u].record_batch_deferral()

        # Execute U0 (+4.0 ms) and U1 (+4.5 ms) in physical chronological order
        for pos in (0, 1):
            slot_start = base_ns + SLOT_OFFSETS_NS[pos]
            slot_end = slot_start + SLOT_NS
            ready_ns = slot_end + DECODE_FORWARD_NS
            fb_pub_ns = slot_end + cfg.channel.feedback_delay_ns
            release_arrivals_up_to(slot_start)

            # At U1 start (+4.5 ms), sample PUCCH SR for UEs with data not granted in this batch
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

    # Flush remaining ready packets on online TSN port for completeness check
    if pending_ready_packets:
        online_tsn_port.enqueue(pending_ready_packets)
    online_tsn_port.advance(None)

    # Exact byte conservation accounting
    costs["acked_ip_bytes"] = sum(b.acked_ip_bytes for b in ue_buffers)
    costs["expired_ip_bytes"] = sum(b.expired_ip_bytes for b in ue_buffers)
    costs["harq_failed_ip_bytes"] = sum(b.harq_failed_ip_bytes for b in ue_buffers)
    costs["unsent_ip_bytes"] = sum(b.unsent_bytes() for b in ue_buffers) + sum(
        m.radio_bytes for m in future_msgs
    )

    conserved = (
        costs["acked_ip_bytes"]
        + costs["expired_ip_bytes"]
        + costs["harq_failed_ip_bytes"]
        + costs["unsent_ip_bytes"]
    )
    assert conserved == costs["input_ip_bytes"], (
        f"Byte conservation violated: {conserved} != {costs['input_ip_bytes']}"
    )
    assert costs["cce_used"] == 4 * costs["grants"]
    assert costs["u0_grants"] + costs["u1_grants"] == costs["grants"]

    # Settle end-to-end TSN delivery under gated TAS vs open port
    ends_gated = simulate_tsn_port(all_egress_packets, cfg.tsn, gated=True)
    ends_open = simulate_tsn_port(all_egress_packets, cfg.tsn, gated=False)
    assert ends_gated == online_tsn_port.ends, "Online vs batch TSN port timestamps diverged!"

    class_total: Counter[str] = Counter()
    class_timely: Counter[str] = Counter()
    ue_total = [0] * cfg.num_ues
    ue_timely = [0] * cfg.num_ues

    timely_gated = 0
    timely_open = 0
    gate_flips = 0
    delays_ms: List[float] = []

    for m in messages:
        class_total[m.class_name] += 1
        ue_total[m.ue] += 1

        # Complete iff all packets of m arrived on TSN egress
        g_times = [ends_gated.get((m.msg_id, pi)) for pi in range(m.num_packets)]
        o_times = [ends_open.get((m.msg_id, pi)) for pi in range(m.num_packets)]

        ok_g = all(t is not None for t in g_times) and max(g_times) <= m.due_ns  # type: ignore[arg-type]
        ok_o = all(t is not None for t in o_times) and max(o_times) <= m.due_ns  # type: ignore[arg-type]

        if all(t is not None for t in g_times):
            delays_ms.append((max(g_times) - m.born_ns) / 1_000_000.0)  # type: ignore[operator]

        if ok_g:
            timely_gated += 1
            class_timely[m.class_name] += 1
            ue_timely[m.ue] += 1
        if ok_o:
            timely_open += 1
        if ok_g != ok_o:
            gate_flips += 1

    total_m = max(1, len(messages))
    ue_rates = tuple(
        (ue_timely[u] / float(ue_total[u])) if ue_total[u] > 0 else 1.0
        for u in range(cfg.num_ues)
    )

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

    delays_ms.sort()
    mean_d = (sum(delays_ms) / len(delays_ms)) if delays_ms else 0.0
    p99_d = delays_ms[min(len(delays_ms) - 1, int(0.99 * len(delays_ms)))] if delays_ms else 0.0

    return EpisodeResult(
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
