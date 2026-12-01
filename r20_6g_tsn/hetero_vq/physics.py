"""Exogenous keyed traffic generator, 3GPP InF correlated channel, and IEEE 802.1Qbv TSN port."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from typing import Deque, Dict, Iterable, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    InFChannelConfig,
    MTU_PAYLOAD_BYTES,
    PERIOD_NS,
    TB_HEAD_BYTES,
    TSNGateConfig,
    UDP_IPV4_BYTES,
    US,
)
from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import (
    inf_dl_nlos_path_loss_db,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import (
    MCS_TABLE_1,
    calculate_tbs,
)


def keyed_u01(namespace: str, episode_id: int, *coords: int | str) -> float:
    """Stateless cryptographic uniform(0, 1) keyed by coordinate tuple."""
    raw = f"{namespace}|{episode_id}|{'|'.join(map(str, coords))}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return (int.from_bytes(digest[:8], "big") + 0.5) / float(1 << 64)


def keyed_normal(namespace: str, episode_id: int, *coords: int | str) -> float:
    u1 = keyed_u01(namespace, episode_id, *coords, "n1")
    u2 = keyed_u01(namespace, episode_id, *coords, "n2")
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@dataclass(frozen=True)
class AppMessage:
    msg_id: int
    ue: int
    class_name: str
    seq_in_ue: int
    born_ns: int
    due_ns: int
    app_bytes: int

    @property
    def num_packets(self) -> int:
        return (self.app_bytes + MTU_PAYLOAD_BYTES - 1) // MTU_PAYLOAD_BYTES

    @property
    def radio_bytes(self) -> int:
        return self.app_bytes + UDP_IPV4_BYTES * self.num_packets


@dataclass(frozen=True)
class EgressPacket:
    msg: AppMessage
    pkt_idx: int
    payload_bytes: int
    ready_ns: int

    @property
    def wire_bytes(self) -> int:
        # UDP/IPv4 (28) + Ethernet MAC/VLAN/FCS (22) + Preamble/SFD (8) + IFG (12) = +70 B
        return max(84, self.payload_bytes + 70)


def generate_workload(split: str, episode_id: int, cfg: CellConfig) -> List[AppMessage]:
    """Generate exogenous 3-class mixed-uplink messages over [0, episode_duration_ns)."""
    ns_tag = f"hetero_vq_traffic_{split}"
    horizon = cfg.episode_duration_ns
    messages: List[AppMessage] = []
    raw_items: List[Tuple[int, int, str, int, int, int]] = []

    for spec in cfg.classes:
        n_ues = len(spec.ue_ids)
        for idx, ue in enumerate(spec.ue_ids):
            if spec.is_periodic:
                # Stagger periodic UEs across 5 ms batch boundaries within their period
                phase_batches = (idx * (spec.period_ns // PERIOD_NS)) // max(1, n_ues)
                # Small sub-ms sensor jitter in [0, 400 us) so arrivals aren't degenerate ties
                jitter_ns = int(keyed_u01(ns_tag, episode_id, "phase", ue) * 400 * US)
                t = phase_batches * PERIOD_NS + jitter_ns
                seq = 0
                while t < horizon:
                    p_b = spec.payload_choices_B[0]
                    d_ns = spec.deadline_choices_ns[0]
                    raw_items.append((t, ue, spec.name, seq, p_b, t + d_ns))
                    t += spec.period_ns
                    seq += 1
            else:
                # Aperiodic arrivals: v1-v3 shifted exponential (default) or v4 uniform inter-arrival
                min_gap_ns = spec.min_gap_ns
                mean_extra_ns = max(1.0, float(spec.period_ns - min_gap_ns))
                if spec.arrival == "uniform":
                    t = int(keyed_u01(ns_tag, episode_id, "init", ue) * spec.max_gap_ns)
                else:
                    u0 = keyed_u01(ns_tag, episode_id, "init", ue)
                    t = int(-spec.period_ns * math.log(u0))
                seq = 0
                while t < horizon:
                    u_sz = keyed_u01(ns_tag, episode_id, "sz", ue, seq)
                    c_idx = int(u_sz * len(spec.payload_choices_B))
                    c_idx = min(c_idx, len(spec.payload_choices_B) - 1)
                    p_b = spec.payload_choices_B[c_idx]
                    u_dl = keyed_u01(ns_tag, episode_id, "dl", ue, seq)
                    d_idx = min(
                        int(u_dl * len(spec.deadline_choices_ns)),
                        len(spec.deadline_choices_ns) - 1,
                    )
                    d_ns = spec.deadline_choices_ns[d_idx]
                    raw_items.append((t, ue, spec.name, seq, p_b, t + d_ns))
                    u_gap = keyed_u01(ns_tag, episode_id, "gap", ue, seq)
                    if spec.arrival == "uniform":
                        t += spec.min_gap_ns + int(u_gap * (spec.max_gap_ns - spec.min_gap_ns))
                    else:
                        t += min_gap_ns + max(1_000, int(-mean_extra_ns * math.log(u_gap)))
                    seq += 1

    raw_items.sort(key=lambda x: (x[0], x[1], x[3]))
    for msg_id, (born, ue, cname, seq, p_b, due) in enumerate(raw_items):
        messages.append(
            AppMessage(
                msg_id=msg_id,
                ue=ue,
                class_name=cname,
                seq_in_ue=seq,
                born_ns=born,
                due_ns=due,
                app_bytes=p_b,
            )
        )
    return messages


class InFCorrelatedChannel:
    """3GPP TR 38.901 InF path-loss + Gauss-Markov time-correlated SINR -> TS 38.214 MCS & HARQ."""

    # Approximate 10% BLER SINR thresholds (dB) for 3GPP MCS Table 1 indices 0..20
    _SINR_THRESH_DB: Tuple[float, ...] = (
        -6.0, -4.2, -2.6, -1.0, 0.5, 2.0, 3.5, 4.8, 6.0, 7.2,
        8.5, 9.8, 11.0, 12.2, 13.5, 14.8, 16.2, 17.5, 18.8, 20.0, 21.2,
    )

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg: InFChannelConfig,
        sinr_offset_db: float = 0.0,
    ):
        self.ns_tag = f"hetero_vq_radio_{split}"
        self.episode_id = episode_id
        self.num_ues = num_ues
        self.total_batches = total_batches
        self.cfg = cfg
        self.sinr_offset_db = sinr_offset_db
        self._tbs_cache: Dict[int, Tuple[int, ...]] = {}
        self.ue_distances_m: List[float] = []
        self.mcs_trace: List[List[int]] = []
        self._build_traces()

    def _sinr_to_mcs(self, sinr_db: float) -> int:
        mcs = self.cfg.min_mcs
        for idx in range(self.cfg.min_mcs, self.cfg.max_mcs + 1):
            if sinr_db >= self._SINR_THRESH_DB[idx]:
                mcs = idx
            else:
                break
        return mcs

    def _build_traces(self) -> None:
        rho = self.cfg.temporal_rho
        innovation_scale = math.sqrt(max(0.0, 1.0 - rho * rho))
        for ue in range(self.num_ues):
            # Place UEs across [20 m, 68 m] in 4 GHz InF-DH hall
            u_d = keyed_u01(self.ns_tag, self.episode_id, "dist", ue)
            dist_m = 20.0 + 48.0 * u_d
            self.ue_distances_m.append(dist_m)
            pl_db = inf_dl_nlos_path_loss_db(dist_m, 4.0)
            # Calibrated reference nominal SNR at 40 m ~ 9.5 dB under TS 38.213 fractional PC (alpha=0.45)
            pl_ref = inf_dl_nlos_path_loss_db(40.0, 4.0)
            mean_sinr_db = 9.5 - 0.55 * (pl_db - pl_ref) + self.sinr_offset_db
            self.ue_mean_sinr_db_list = getattr(self, "ue_mean_sinr_db_list", [])
            self.ue_mean_sinr_db_list.append(mean_sinr_db)

            z = keyed_normal(self.ns_tag, self.episode_id, "z0", ue)
            row: List[int] = []
            for b in range(self.total_batches + 2):
                # 4.2 dB dynamic shadowing + small-scale envelope variation
                inst_sinr_db = mean_sinr_db + 4.2 * z
                row.append(self._sinr_to_mcs(inst_sinr_db))
                eps = keyed_normal(self.ns_tag, self.episode_id, "innovation", ue, b)
                z = rho * z + innovation_scale * eps
            self.mcs_trace.append(row)

    def public_mean_mcs(self, ue: int) -> int:
        """Long-term large-scale RSRP/SRS average MCS (public path-loss geometry)."""
        return self._sinr_to_mcs(self.ue_mean_sinr_db_list[ue])

    def actual_mcs(self, ue: int, batch: int) -> int:
        return self.mcs_trace[ue][min(batch, len(self.mcs_trace[ue]) - 1)]

    def public_mcs(self, ue: int, batch: int) -> int:
        """Strictly causal public SRS/CQI MCS (1-batch measurement lag)."""
        return self.actual_mcs(ue, max(0, batch - 1))

    def width_table(self, mcs: int) -> Tuple[int, ...]:
        """Net IP bytes carried by 0..prbs_per_slot PRBs at given MCS."""
        if mcs not in self._tbs_cache:
            qm, r_code = MCS_TABLE_1[mcs]
            table = [0]
            for w in range(1, self.cfg.prbs_per_slot + 1):
                tbs = calculate_tbs(132 * w, qm, r_code)[0] // 8
                table.append(max(0, tbs - TB_HEAD_BYTES))
            self._tbs_cache[mcs] = tuple(table)
        return self._tbs_cache[mcs]

    def min_width_for_bytes(self, mcs: int, target_bytes: int, max_width: int) -> int:
        """Smallest PRB width in 1..max_width carrying >= target_bytes (or canonical max_width)."""
        if max_width <= 0:
            return 0
        table = self.width_table(mcs)
        hi = min(self.cfg.prbs_per_slot, max_width)
        if target_bytes <= 0:
            return 1
        lo = 1
        while lo < hi:
            mid = (lo + hi) // 2
            if table[mid] >= target_bytes:
                hi = mid
            else:
                lo = mid + 1
        # Canonicalize plateau
        cap = table[lo]
        while lo > 1 and table[lo - 1] == cap:
            lo -= 1
        return lo

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        """Exogenous CRC outcome keyed strictly by (episode, batch, pos, ue, attempt)."""
        if self.cfg.bler_init <= 0.0:
            return True
        # Slightly higher residual BLER when actual MCS > public MCS (link adaptation mismatch!)
        pub_m = self.public_mcs(ue, batch)
        act_m = self.actual_mcs(ue, batch)
        mismatch_mult = 1.6 if act_m < pub_m else (0.85 if act_m > pub_m else 1.0)
        base_bler = min(0.45, self.cfg.bler_init * mismatch_mult)
        bler = base_bler if attempt <= 1 else base_bler * (self.cfg.bler_retx_factor ** (attempt - 1))
        u = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt)
        return u >= bler


class TSNEgressPort:
    """Incremental & batch IEEE 802.1Qbv cyclic TAS port simulator (single source of truth).

    Class priority order at TSN bridge: motion_plc (0) > async_event (1) > vision_sensor (2).
    Non-preemptive frame transmission; under gated=True, entire wire frame (incl. IFG) must
    fit inside [cycle*k + window_open_offset_ns, cycle*k + window_open_offset_ns + window_duration_ns].
    """

    PRIO_MAP: Dict[str, int] = {"motion_plc": 0, "async_event": 1, "vision_sensor": 2}

    def __init__(self, tsn: TSNGateConfig, gated: bool = True):
        self.tsn = tsn
        self.gated = gated
        self.queues: Tuple[Deque[EgressPacket], ...] = (deque(), deque(), deque())
        self.port_free_ns: int = 0
        self.ends: Dict[Tuple[int, int], int] = {}
        self.completed_packets: List[Tuple[int, EgressPacket]] = []

    def wire_duration_ns(self, wire_b: int) -> int:
        return (wire_b * 8_000_000_000 + self.tsn.bps - 1) // self.tsn.bps

    def earliest_gate_start(self, t_earliest: int, dur_ns: int) -> int:
        if not self.gated:
            return t_earliest
        if dur_ns > self.tsn.window_duration_ns:
            raise ValueError(
                f"frame duration {dur_ns} ns exceeds TAS window {self.tsn.window_duration_ns} ns"
            )
        cyc = self.tsn.cycle_ns
        off = self.tsn.window_open_offset_ns
        k = max(0, (t_earliest - off) // cyc)
        while True:
            win_open = k * cyc + off
            win_close = win_open + self.tsn.window_duration_ns
            start = max(t_earliest, win_open)
            if start + dur_ns <= win_close:
                return start
            k += 1

    def enqueue(self, packets: Iterable[EgressPacket]) -> None:
        ordered = sorted(
            packets,
            key=lambda p: (p.ready_ns, self.PRIO_MAP[p.msg.class_name], p.msg.msg_id, p.pkt_idx),
        )
        for pkt in ordered:
            self.queues[self.PRIO_MAP[pkt.msg.class_name]].append(pkt)

    def advance(self, start_strict_before_ns: int | None = None) -> List[Tuple[int, EgressPacket]]:
        """Advance port transmissions; if start_strict_before_ns is given, only start frames < bound."""
        newly_done: List[Tuple[int, EgressPacket]] = []
        while any(self.queues):
            candidates = []
            for prio, q in enumerate(self.queues):
                if not q:
                    continue
                pkt = q[0]
                dur = self.wire_duration_ns(pkt.wire_bytes)
                start = self.earliest_gate_start(max(self.port_free_ns, pkt.ready_ns), dur)
                candidates.append((start, prio, dur))
            start, prio, dur = min(candidates)
            if start_strict_before_ns is not None and start >= start_strict_before_ns:
                break
            pkt = self.queues[prio].popleft()
            fcs_dur = self.wire_duration_ns(pkt.wire_bytes - 12)
            end_ns = start + fcs_dur
            self.ends[(pkt.msg.msg_id, pkt.pkt_idx)] = end_ns
            self.completed_packets.append((end_ns, pkt))
            newly_done.append((end_ns, pkt))
            self.port_free_ns = start + dur
        return newly_done


def simulate_tsn_port(
    packets: Iterable[EgressPacket], tsn: TSNGateConfig, gated: bool
) -> Dict[Tuple[int, int], int]:
    """Batch IEEE 802.1Qbv cyclic TAS port simulation."""
    port = TSNEgressPort(tsn=tsn, gated=gated)
    port.enqueue(packets)
    port.advance(None)
    return port.ends
