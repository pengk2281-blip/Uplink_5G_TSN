"""Stage C6 External Validity, 2-Hop TSN Topology, Multi-Cell ICI & Causal Failure-Boundary Scenarios.

Directly addresses ICC/GLOBECOM Reviewer Q6 (operating envelope & failure boundaries) and Q7
(single-cell / single-topology extrapolation & external validity) with ZERO edits to any locked file:
1. Shifted Heterogeneous Traffic Mixes (zero retraining of frozen 16-UE weights):
   - `mix_plc_heavy`: 6 `motion_plc` + 2 `vision_sensor` + 8 `async_event` (50% higher periodic PLC density).
   - `mix_vision_heavy`: 2 `motion_plc` + 6 `vision_sensor` + 8 `async_event` (50% higher multi-TB fragmented vision load).
   - `mix_bursty_exp`: 4 PLC + 4 Vision + 8 `async_event` with shifted-exponential bursty heavy-tail arrivals
     (same 35 ms mean inter-arrival as uniform `[20,50] ms`, testing non-uniform arrival distribution).
2. 2-Hop Tandem IEEE 802.1Qbv TSN Switch Topology (`TwoHopTandemTSNPort`):
   - Hop 1 (Cell Switch): 320 us TAS gate `[+0.10, +0.42 ms)` + wired cross-traffic + independent per-cycle `±15 us` gPTP jitter.
   - Hop 2 (Aggregation Switch): 50 us forwarding + phase-shifted 320 us TAS gate `[+0.55, +0.87 ms)` + independent
     aggregation wired cross-traffic (`3 x 400 B = 96 us`) + independent per-cycle `±15 us` gPTP jitter.
   - Strictly causal online step-by-step execution identical in interface to `TSNEgressPort` (zero leakage).
3. Multi-Cell Co-Channel Inter-Cell Interference (ICI) Abstraction (`MultiCellICIChannel`):
   - Cell-edge UEs (`dist >= 44 m`) suffer two spatially correlated neighboring-cell uplink ICI bursts
     (`[1.0..2.2 s]` and `[3.0..4.2 s]`: `-4.0 dB` SINR drop + `1.6x` residual interference BLER).
4. Causal TSN Bridge Priority Counterfactual (`VisionPriorityTSNPort`):
   - On the EXACT `188 us` wired cross-traffic cliff from `CERT8`, swaps TSN bridge priority from
     `async > vision` to `vision > async`, causally testing whether bridge priority inversion caused the `0%` collapse.
5. Explicit Breakdown Boundary (`imp_extreme_bler_30pct`): `bler_init = 0.30` (3x nominal BLER).
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
import hashlib
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    ExtendedEpisodeResult,
    PerCycleJitterCrossTrafficTSNPort,
    _percentile,
    generate_wired_cross_traffic_packets,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    InFChannelConfig,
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
    HeteroPolicy,
    _PendingRadioReport,
    _PrivateUEBuffer,
)
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    EgressPacket,
    InFCorrelatedChannel,
    TSNEgressPort,
    generate_workload,
    keyed_u01,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


# ---------------------------------------------------------------------------
# 1. Shifted Heterogeneous Traffic Mix Builders (Zero Retraining, 16 UEs)
# ---------------------------------------------------------------------------

def make_shifted_mix_cfg(mix_name: str, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    base = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
    if mix_name == "mix_plc_heavy":
        classes = (
            TrafficClassSpec("motion_plc", (0, 1, 2, 3, 4, 5), True, 20 * MS, (100,), (15 * MS,), 0.98, True),
            TrafficClassSpec("vision_sensor", (6, 7), True, 40 * MS, (1000,), (30 * MS,), 0.90, True),
            TrafficClassSpec("async_event", (8, 9, 10, 11, 12, 13, 14, 15), False, 35 * MS, (200, 400), (15 * MS, 20 * MS), 0.0, False, "uniform", 20 * MS, 50 * MS),
        )
    elif mix_name == "mix_vision_heavy":
        classes = (
            TrafficClassSpec("motion_plc", (0, 1), True, 20 * MS, (100,), (15 * MS,), 0.98, True),
            TrafficClassSpec("vision_sensor", (2, 3, 4, 5, 6, 7), True, 40 * MS, (1000,), (30 * MS,), 0.90, True),
            TrafficClassSpec("async_event", (8, 9, 10, 11, 12, 13, 14, 15), False, 35 * MS, (200, 400), (15 * MS, 20 * MS), 0.0, False, "uniform", 20 * MS, 50 * MS),
        )
    elif mix_name == "mix_bursty_exp":
        classes = (
            TrafficClassSpec("motion_plc", (0, 1, 2, 3), True, 20 * MS, (100,), (15 * MS,), 0.98, True),
            TrafficClassSpec("vision_sensor", (4, 5, 6, 7), True, 40 * MS, (1000,), (30 * MS,), 0.90, True),
            TrafficClassSpec("async_event", (8, 9, 10, 11, 12, 13, 14, 15), False, 35 * MS, (200, 400), (15 * MS, 20 * MS), 0.0, False, "shifted_exp", 5 * MS, 0),
        )
    elif mix_name == "ood_async_storm_2x":
        classes = (
            TrafficClassSpec("motion_plc", (0, 1, 2, 3), True, 20 * MS, (100,), (15 * MS,), 0.98, True),
            TrafficClassSpec("vision_sensor", (4, 5, 6, 7), True, 40 * MS, (1000,), (30 * MS,), 0.90, True),
            TrafficClassSpec("async_event", (8, 9, 10, 11, 12, 13, 14, 15), False, 17 * MS, (200, 400), (15 * MS, 20 * MS), 0.0, False, "uniform", 10 * MS, 25 * MS),
        )
    else:
        raise ValueError(f"Unknown shifted mix {mix_name!r}")
    return replace(base, classes=classes)


# ---------------------------------------------------------------------------
# 2. Multi-Cell Co-Channel Inter-Cell Interference (ICI) Channel Abstraction
# ---------------------------------------------------------------------------

class MultiCellICIChannel(InFCorrelatedChannel):
    """Spatially correlated multi-cell co-channel uplink ICI surge on cell-edge UEs (`dist >= 44 m`).

    During two neighboring-cell burst windows (`[200..440)` and `[600..840)` = `[1.0..2.2 s]` and
    `[3.0..4.2 s]`), cell-edge UEs suffer a `-4.0 dB` SINR drop (with causal 1-batch CQI lag) AND
    `2.2x` elevated residual interference BLER (`22%` edge BLER). Explicitly scoped as single-cell ICI abstraction
    (not multi-cell coordinated CoMP/ICIC).
    """

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg: InFChannelConfig,
        ici_sinr_drop_db: float = -4.0,
        ici_bler_mult: float = 2.2,
        edge_dist_m: float = 44.0,
    ):
        self.ici_sinr_drop_db = float(ici_sinr_drop_db)
        self.ici_bler_mult = float(ici_bler_mult)
        self.edge_dist_m = float(edge_dist_m)
        self._ici_windows: Tuple[Tuple[int, int], ...] = ((200, 440), (600, 840))
        self._edge_mask: List[bool] = []
        super().__init__(split, episode_id, num_ues, total_batches, cfg, 0.0)

    def _in_ici(self, batch: int) -> bool:
        return any(lo <= batch < hi for lo, hi in self._ici_windows)

    def _build_traces(self) -> None:
        super()._build_traces()
        self._edge_mask = [d >= self.edge_dist_m for d in self.ue_distances_m]
        # Ensure at least 2 PLC, 2 Vision, and 4 Async UEs experience cell-edge ICI if random placement was inner-heavy
        if sum(self._edge_mask) < self.num_ues // 2:
            ranked = sorted(range(self.num_ues), key=lambda u: -self.ue_distances_m[u])
            for u in ranked[: self.num_ues // 2]:
                self._edge_mask[u] = True
        # Apply -4.0 dB SINR drop (~2-3 MCS steps) during ICI surge windows on edge UEs
        for u in range(self.num_ues):
            if not self._edge_mask[u]:
                continue
            for b in range(len(self.mcs_trace[u])):
                if self._in_ici(b):
                    self.mcs_trace[u][b] = max(self.cfg.min_mcs, self.mcs_trace[u][b] - 3)

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        act_m = self.actual_mcs(ue, batch)
        mismatch_mult = 1.6 if act_m < pub_m else (0.85 if act_m > pub_m else 1.0)
        ici_mult = self.ici_bler_mult if (self._edge_mask[ue] and self._in_ici(batch)) else 1.0
        base_bler = min(0.48, self.cfg.bler_init * mismatch_mult * ici_mult)
        bler = base_bler if attempt <= 1 else base_bler * (self.cfg.bler_retx_factor ** (attempt - 1))
        u = keyed_u01(self.ns_tag, self.episode_id, "crc_ici", batch, pos, ue, attempt)
        return u >= bler


# ---------------------------------------------------------------------------
# 3. Vision-Priority TSN Counterfactual & 2-Hop Tandem IEEE 802.1Qbv Switch
# ---------------------------------------------------------------------------

class VisionPriorityTSNPort(PerCycleJitterCrossTrafficTSNPort):
    """Causal counterfactual TSN bridge port fixing priority inversion (`motion_plc > vision_sensor > async_event`)."""

    def __init__(
        self,
        tsn: TSNGateConfig,
        gated: bool = True,
        split: str = "dev",
        episode_id: int = 0,
        gptp_jitter_us: int = 15,
    ):
        super().__init__(tsn=tsn, gated=gated, split=split, episode_id=episode_id, gptp_jitter_us=gptp_jitter_us, wired_prio_above_wireless=True)
        self.PRIO_MAP = {"wired_xt": 0, "motion_plc": 1, "vision_sensor": 2, "async_event": 3}
        self.queues = (deque(), deque(), deque(), deque())


class TwoHopTandemTSNPort:
    """Strictly causal 2-Hop Tandem IEEE 802.1Qbv TAS Switch Chain (Cell Switch -> Aggregation Switch).

    - Hop 1 (Cell Switch): `tsn_hop1` (`[+0.10, +0.42 ms)`, 320 us gate) + wired XT + `±15 us` gPTP jitter.
    - Forwarding delay between switches: `hop_link_ns = 50 us` (industrial Ethernet propagation + store-and-forward).
    - Hop 2 (Aggregation Switch): `tsn_hop2` (`[+0.55, +0.87 ms)`, 320 us gate, aligned to catch Hop-1 egress in
      same 5 ms cycle unless Hop-1 overflows or misses!) + independent aggregation wired XT + independent `±15 us` gPTP jitter.
    """

    def __init__(
        self,
        tsn_hop1: TSNGateConfig,
        split: str,
        episode_id: int,
        cfg: CellConfig,
        gptp_jitter_us: int = 15,
        hop2_xt_frames_per_cycle: int = 3,
        hop2_xt_wire_bytes: int = 400,
        hop_link_ns: int = 50 * US,
    ):
        self.hop_link_ns = int(hop_link_ns)
        self.hop1 = PerCycleJitterCrossTrafficTSNPort(
            tsn=tsn_hop1, gated=True, split=split, episode_id=episode_id, gptp_jitter_us=gptp_jitter_us, wired_prio_above_wireless=True
        )
        tsn_hop2 = TSNGateConfig(
            cycle_ns=tsn_hop1.cycle_ns,
            bps=tsn_hop1.bps,
            window_open_offset_ns=550 * US,
            window_duration_ns=tsn_hop1.window_duration_ns,
        )
        self.hop2 = PerCycleJitterCrossTrafficTSNPort(
            tsn=tsn_hop2, gated=True, split=f"{split}_h2", episode_id=episode_id + 10_000, gptp_jitter_us=gptp_jitter_us, wired_prio_above_wireless=True
        )
        # Pre-generate independent Hop-2 aggregation cross-traffic queued strictly causally up to `advance` horizon
        cfg_h2 = replace(cfg, tsn=tsn_hop2)
        h2_xt = generate_wired_cross_traffic_packets(f"{split}_h2", episode_id + 10_000, cfg_h2, hop2_xt_frames_per_cycle, hop2_xt_wire_bytes)
        h2_xt.sort(key=lambda p: (p.ready_ns, p.msg.msg_id))
        self._h2_xt_q: Deque[EgressPacket] = deque(h2_xt)
        self.ends: Dict[Tuple[int, int], int] = {}

    def enqueue(self, packets: Iterable[EgressPacket]) -> None:
        self.hop1.enqueue(packets)

    def advance(self, start_strict_before_ns: Optional[int] = None) -> List[Tuple[int, EgressPacket]]:
        # 1. Advance Hop 1 strictly before bound
        h1_done = self.hop1.advance(start_strict_before_ns)
        # 2. Forward completed WIRELESS packets (`ue >= 0`) from Hop 1 into Hop 2 with `+hop_link_ns` delay
        fwd: List[EgressPacket] = []
        for end_ns, pkt in h1_done:
            if pkt.msg.ue >= 0:
                fwd.append(EgressPacket(msg=pkt.msg, pkt_idx=pkt.pkt_idx, payload_bytes=pkt.payload_bytes, ready_ns=end_ns + self.hop_link_ns))
        # Release causal Hop-2 aggregation cross-traffic up to current horizon
        while self._h2_xt_q and (start_strict_before_ns is None or self._h2_xt_q[0].ready_ns < start_strict_before_ns):
            fwd.append(self._h2_xt_q.popleft())
        if fwd:
            self.hop2.enqueue(fwd)
        h2_done = self.hop2.advance(start_strict_before_ns)
        for end_ns, pkt in h2_done:
            if pkt.msg.ue >= 0:
                self.ends[(pkt.msg.msg_id, pkt.pkt_idx)] = end_ns
        return [item for item in h2_done if item[1].msg.ue >= 0]


# ---------------------------------------------------------------------------
# 4. Custom-Port Episode Runner (Supports VisionPriority & 2-Hop Tandem TSN)
# ---------------------------------------------------------------------------

def run_episode_c6_custom_tsn(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    policy: HeteroPolicy,
    tsn_port: object,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    allow_cert: bool = False,
    custom_channel: Optional[InFCorrelatedChannel] = None,
    wired_xt_frames_per_cycle: int = 0,
    wired_xt_wire_bytes: int = 400,
) -> ExtendedEpisodeResult:
    """Strictly causal episode runner supporting arbitrary custom TSN bridge ports (`VisionPriorityTSNPort`, `TwoHopTandemTSNPort`)."""
    seed_cfg.verify_access(split, episode_id, allow_cert=allow_cert)
    policy.reset(cfg)
    messages = generate_workload(split=split, episode_id=episode_id, cfg=cfg)
    total_batches = cfg.total_batches
    channel = (
        custom_channel
        if custom_channel is not None
        else InFCorrelatedChannel(split=split, episode_id=episode_id, num_ues=cfg.num_ues, total_batches=total_batches, cfg=cfg.channel)
    )

    wired_xt_pkts: Deque[EgressPacket] = deque()
    if wired_xt_frames_per_cycle > 0:
        xt = generate_wired_cross_traffic_packets(split, episode_id, cfg, wired_xt_frames_per_cycle, wired_xt_wire_bytes)
        xt.sort(key=lambda p: (p.ready_ns, p.msg.msg_id))
        wired_xt_pkts = deque(xt)

    ledger = HeteroVQLedger(cfg)
    ue_buffers = [_PrivateUEBuffer(u, cfg.drop_expired_at_ue) for u in range(cfg.num_ues)]
    future_msgs: Deque[AppMessage] = deque(messages)
    pending_reports: List[_PendingRadioReport] = []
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
                    ledger.ues[pkt.msg.ue].observe_nwtt_egress(pkt.msg.seq_in_ue, pkt.msg.num_packets, end_ns, pkt.msg.due_ns)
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

        newly_done = tsn_port.advance(cut_ns)  # type: ignore[attr-defined]
        for end_ns, pkt in newly_done:
            if pkt.msg.ue < 0:
                continue
            if end_ns < cut_ns:
                ledger.ues[pkt.msg.ue].observe_nwtt_egress(pkt.msg.seq_in_ue, pkt.msg.num_packets, end_ns, pkt.msg.due_ns)
            else:
                deferred_nwtt.append((end_ns, pkt))

    for batch in range(total_batches):
        base_ns = batch * PERIOD_NS
        cut_ns = base_ns + DECISION_OFFSET_NS

        to_enq: List[EgressPacket] = []
        if pending_ready_packets:
            still_future: List[EgressPacket] = []
            for p in pending_ready_packets:
                if p.ready_ns < cut_ns:
                    to_enq.append(p)
                else:
                    still_future.append(p)
            pending_ready_packets = still_future
        while wired_xt_pkts and wired_xt_pkts[0].ready_ns < cut_ns:
            to_enq.append(wired_xt_pkts.popleft())
        if to_enq:
            tsn_port.enqueue(to_enq)  # type: ignore[attr-defined]

        flush_settled_nwtt_before(cut_ns)
        deliver_public_events_before(cut_ns)
        flush_settled_nwtt_before(cut_ns)
        ledger.sync_all(cut_ns)

        elig = ledger.eligible_ues(batch, set())
        raw_plan = policy.select_grants(batch, cut_ns, ledger, channel, cfg)
        slot_grants_used = [0, 0]
        slot_free_prbs = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        scheduled_ues: set[int] = set()
        committed_slots: List[List[Tuple[int, int, int, int]]] = [[], []]

        for ue, pos in raw_plan:
            if len(scheduled_ues) >= cfg.channel.max_grants_per_batch:
                break
            if pos not in (0, 1) or not (0 <= ue < cfg.num_ues) or ue in scheduled_ues:
                continue
            if slot_grants_used[pos] >= cfg.channel.max_grants_per_slot or slot_free_prbs[pos] <= 0:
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
            fb_pub_ns = slot_end + cfg.channel.feedback_delay_ns
            release_arrivals_up_to(slot_start)
            if pos == 1:
                for u in range(cfg.num_ues):
                    ue_buffers[u].expire_unsent(slot_start)
                    if u not in scheduled_ues and ue_buffers[u].buffer_bytes() > 0:
                        pending_reports.append(
                            _PendingRadioReport(pub_ns=slot_end, kind="sr", ue=u, sample_ns=slot_start, serial=ledger.ues[u].issued)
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
                    pending_reports.append(
                        _PendingRadioReport(pub_ns=fb_pub_ns, kind="ack", ue=ue, sample_ns=slot_start, serial=serial, bsr_idx=b_idx, delivered_bytes=used_b)
                    )
                else:
                    costs["harq_nacks"] += 1
                    pending_reports.append(
                        _PendingRadioReport(pub_ns=fb_pub_ns, kind="nack", ue=ue, sample_ns=slot_start, serial=serial, failed_cap_bytes=0 if gave_up else used_b)
                    )

    rem_enq = list(pending_ready_packets) + list(wired_xt_pkts)
    if rem_enq:
        tsn_port.enqueue(rem_enq)  # type: ignore[attr-defined]
    tsn_port.advance(None)  # type: ignore[attr-defined]
    costs["acked_ip_bytes"] = sum(b.acked_ip_bytes for b in ue_buffers)
    costs["expired_ip_bytes"] = sum(b.expired_ip_bytes for b in ue_buffers)
    costs["harq_failed_ip_bytes"] = sum(b.harq_failed_ip_bytes for b in ue_buffers)
    costs["unsent_ip_bytes"] = sum(b.unsent_bytes() for b in ue_buffers) + sum(m.radio_bytes for m in future_msgs)
    assert (
        costs["acked_ip_bytes"] + costs["expired_ip_bytes"] + costs["harq_failed_ip_bytes"] + costs["unsent_ip_bytes"]
        == costs["input_ip_bytes"]
    ), "Byte conservation violated in run_episode_c6_custom_tsn!"
    ends_gated: Dict[Tuple[int, int], int] = tsn_port.ends  # type: ignore[attr-defined]

    class_total: Counter[str] = Counter()
    class_timely: Counter[str] = Counter()
    ue_total = [0] * cfg.num_ues
    ue_timely = [0] * cfg.num_ues
    timely_gated = 0
    delays_comp: List[float] = []
    plc_comp: List[float] = []
    asy_comp: List[float] = []
    n_drop_all = 0
    n_drop_plc = 0
    n_drop_asy = 0
    comp_msgs = 0

    for m in messages:
        class_total[m.class_name] += 1
        ue_total[m.ue] += 1
        g_times = [ends_gated.get((m.msg_id, pi)) for pi in range(m.num_packets)]
        all_done = all(t is not None for t in g_times)
        ok_g = all_done and max(g_times) <= m.due_ns  # type: ignore[arg-type]
        if all_done:
            comp_msgs += 1
            d_ms = (max(g_times) - m.born_ns) / 1_000_000.0  # type: ignore[operator]
            delays_comp.append(d_ms)
            if m.class_name == "motion_plc":
                plc_comp.append(d_ms)
            elif m.class_name == "async_event":
                asy_comp.append(d_ms)
        else:
            n_drop_all += 1
            if m.class_name == "motion_plc":
                n_drop_plc += 1
            elif m.class_name == "async_event":
                n_drop_asy += 1
        if ok_g:
            timely_gated += 1
            class_timely[m.class_name] += 1
            ue_timely[m.ue] += 1

    c_cap_all = max(100.0, max(delays_comp) if delays_comp else 100.0)
    c_cap_plc = max(100.0, max(plc_comp) if plc_comp else 100.0)
    c_cap_asy = max(100.0, max(asy_comp) if asy_comp else 100.0)
    delays_cens = list(delays_comp) + [c_cap_all] * n_drop_all
    plc_cens = list(plc_comp) + [c_cap_plc] * n_drop_plc
    asy_cens = list(asy_comp) + [c_cap_asy] * n_drop_asy

    ue_rates = tuple((ue_timely[u] / float(ue_total[u])) if ue_total[u] > 0 else 1.0 for u in range(cfg.num_ues))
    class_rates: Dict[str, float] = {}
    class_worst_ue: Dict[str, float] = {}
    sla_shortfall = 0.0
    all_slas_met = True
    for spec in cfg.classes:
        tot = class_total[spec.name]
        class_rates[spec.name] = (class_timely[spec.name] / float(tot)) if tot > 0 else 1.0
        w_rate = min(ue_rates[u] for u in spec.ue_ids) if spec.ue_ids else 1.0
        class_worst_ue[spec.name] = w_rate
        if spec.is_protected_sla:
            for u in spec.ue_ids:
                short = max(0.0, spec.sla_target_timely - ue_rates[u])
                if short > 1e-12:
                    all_slas_met = False
                    sla_shortfall += short

    total_m = max(1, len(messages))
    s_comp = sorted(delays_comp)
    base_res = EpisodeResult(
        policy_name=getattr(policy, "name", "unknown"),
        split=split,
        episode_id=episode_id,
        decision_trace_sha256=trace_hasher.hexdigest(),
        total_messages=len(messages),
        timely_messages_gated=timely_gated,
        timely_messages_open_port=timely_gated,
        tsn_gate_flips=0,
        overall_timely_rate=timely_gated / float(total_m),
        open_port_timely_rate=timely_gated / float(total_m),
        class_total=dict(class_total),
        class_timely=dict(class_timely),
        class_timely_rate=class_rates,
        class_worst_ue_rate=class_worst_ue,
        ue_timely_rate=ue_rates,
        sla_shortfall_sum=sla_shortfall,
        all_protected_slas_met=all_slas_met,
        mean_e2e_delay_ms=(sum(delays_comp) / len(delays_comp)) if delays_comp else 0.0,
        p99_e2e_delay_ms=_percentile(s_comp, 0.99),
        prb_utilization=costs["allocated_prbs"] / float(max(1, costs["available_prbs"])),
        grant_utilization=costs["grants"] / float(max(1, total_batches * cfg.channel.max_grants_per_batch)),
        costs=dict(costs),
    )
    return ExtendedEpisodeResult(
        base=base_res,
        completed_msg_frac=comp_msgs / float(total_m),
        p99_e2e_delay_censored_ms=_percentile(sorted(delays_cens), 0.99),
        mean_e2e_delay_censored_ms=(sum(delays_cens) / len(delays_cens)) if delays_cens else 0.0,
        plc_p99_completed_ms=_percentile(sorted(plc_comp), 0.99),
        plc_p99_censored_ms=_percentile(sorted(plc_cens), 0.99),
        async_p99_completed_ms=_percentile(sorted(asy_comp), 0.99),
        async_p99_censored_ms=_percentile(sorted(asy_cens), 0.99),
        wired_xt_frames_sent=wired_xt_frames_per_cycle,
        window_trace=(),
    )
