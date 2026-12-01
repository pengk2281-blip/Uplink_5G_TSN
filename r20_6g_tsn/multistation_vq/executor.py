"""Shared causal discrete-event executor with HARQ retransmission and TSN egress settlement."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import heapq
from typing import Callable, Deque, Dict, List, Optional, Protocol, Sequence, Tuple

from r20_6g_tsn.multistation_vq.channel_harq import WirelessChannel
from r20_6g_tsn.multistation_vq.config import (
    BASE_DECODE_DELAY_NS,
    E1Config,
    PERIODIC_PERIOD_NS,
    PERIODIC_TTL_NS,
    PERIOD_NS,
    POSITION_OFFSETS_NS,
    SLOT_NS,
)
from r20_6g_tsn.multistation_vq.vq_ledger import VQLedger
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_index
from tools import check_mira_uplink_service as mira
from tools import replay_workcell_gateways as rw


GATE = rw.GATE
CLASSES = ("async", "periodic")


@dataclass
class PendingPacket:
    msg: rw.Record
    index: int
    payload: int


@dataclass
class FailedTB:
    remaining_bytes: int
    original_bytes: int
    packets: List[PendingPacket]
    attempts: int
    retx_ready_ns: int


class SchedulerPolicy(Protocol):
    """Interface shared by all non-learning baselines and future E2 RL policies."""

    name: str
    is_fixed: bool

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
        ...


class HarqDataPlane:
    """Private UE queues and HARQ retransmission buffers; invisible to schedulers."""

    def __init__(self, records: Sequence[rw.Record], gateways: int):
        self.future: Deque[rw.Record] = deque(records)
        self.queues: List[List[Deque[mira.Upload]]] = [
            [deque(), deque()] for _ in range(gateways)
        ]
        self.bytes: List[List[int]] = [[0, 0] for _ in range(gateways)]
        self.harq_buffers: List[Deque[FailedTB]] = [deque() for _ in range(gateways)]
        self.delivered_packets: List[mira.Packet] = []

    def release(self, now_ns: int) -> None:
        while self.future and self.future[0].born <= now_ns:
            msg = self.future.popleft()
            traffic = int(msg.flow != mira.HEAT)
            self.queues[msg.gateway][traffic].append(mira.Upload(msg))
            self.bytes[msg.gateway][traffic] += msg.radio_bytes

    def has_ready_harq(self, gw: int, now_ns: int) -> bool:
        buf = self.harq_buffers[gw]
        return bool(buf) and buf[0].retx_ready_ns <= now_ns

    def has_any_pending_work(self, gw: int) -> bool:
        return any(self.bytes[gw]) or bool(self.harq_buffers[gw])

    def has_ready_work(self, gw: int, now_ns: int) -> bool:
        return any(self.bytes[gw]) or self.has_ready_harq(gw, now_ns)

    def _pack_fresh(self, gw: int, capacity: int) -> Tuple[int, List[PendingPacket]]:
        remaining = capacity
        staged: List[PendingPacket] = []
        for traffic, queue in enumerate(self.queues[gw]):
            while queue and remaining > 0:
                head = queue[0]
                before_len = len(staged)
                # Pack into temporary packet list with placeholder ready=0
                tmp: List[mira.Packet] = []
                taken = head.send(remaining, 0, tmp)
                self.bytes[gw][traffic] -= taken
                remaining -= taken
                for pkt in tmp:
                    staged.append(PendingPacket(pkt.msg, pkt.index, pkt.payload))
                if head.sent == head.msg.radio_bytes:
                    queue.popleft()
        return capacity - remaining, staged

    def transmit(
        self,
        gw: int,
        capacity: int,
        batch: int,
        pos: int,
        start_ns: int,
        decode_ready_ns: int,
        feedback_public_ns: int,
        channel: WirelessChannel,
    ) -> Tuple[int, bool, bool, int]:
        """Execute one uplink transmission (HARQ retransmission if ready, else fresh TB).

        Returns:
            (used_bytes, decoded_ok, is_retx, attempt_number)
        """
        if self.has_ready_harq(gw, start_ns):
            tb = self.harq_buffers[gw][0]
            attempt = tb.attempts + 1
            served_now = min(capacity, tb.remaining_bytes)
            ok = channel.decode_succeeds(gw, batch, pos, attempt)
            if ok:
                tb.remaining_bytes -= served_now
                tb.attempts = attempt
                if tb.remaining_bytes <= 0:
                    self.harq_buffers[gw].popleft()
                    for p in tb.packets:
                        self.delivered_packets.append(
                            mira.Packet(p.msg, p.index, p.payload, decode_ready_ns)
                        )
                else:
                    # Partial RLC-level re-segmentation under deep fading
                    tb.retx_ready_ns = feedback_public_ns
                return served_now, True, True, attempt
            tb.attempts = attempt
            tb.retx_ready_ns = feedback_public_ns
            return served_now, False, True, attempt

        used, staged = self._pack_fresh(gw, capacity)
        if used == 0:
            return 0, True, False, 1
        ok = channel.decode_succeeds(gw, batch, pos, 1)
        if ok:
            for p in staged:
                self.delivered_packets.append(
                    mira.Packet(p.msg, p.index, p.payload, decode_ready_ns)
                )
            return used, True, False, 1
        self.harq_buffers[gw].append(
            FailedTB(
                remaining_bytes=used,
                original_bytes=used,
                packets=staged,
                attempts=1,
                retx_ready_ns=feedback_public_ns,
            )
        )
        return used, False, False, 1

    def total_unsent_bytes(self) -> int:
        queued = sum(sum(pair) for pair in self.bytes)
        in_harq = sum(tb.remaining_bytes for buf in self.harq_buffers for tb in buf)
        unreleased = sum(msg.radio_bytes for msg in self.future)
        return queued + in_harq + unreleased


def _settle_endpoints(
    records: Sequence[rw.Record], packets: Sequence[mira.Packet]
) -> Dict[int, dict]:
    gated = mira.transmit_port(packets, GATE, "work_conserving")
    opened = mira.transmit_port(packets, GATE, "open")
    arrivals = {(p.msg.key, p.index): p.ready for p in packets}
    output: Dict[int, dict] = {}
    for msg in records:
        key = msg.key, (msg.size - 1) // mira.MTU_PAYLOAD
        end_ns = gated.get(key)
        open_end_ns = opened.get(key)
        port_ns = arrivals.get(key)
        output[msg.key] = {
            "id": msg.key,
            "gateway": msg.gateway,
            "flow": msg.traffic_class,
            "src": msg.origin,
            "dst": msg.destination,
            "born_ns": msg.born,
            "deadline_ns": msg.due,
            "payload_B": msg.size,
            "last_packet_port_ns": port_ns,
            "end_ns": end_ns,
            "open_end_ns": open_end_ns,
            "timely": end_ns is not None and end_ns <= msg.due,
            "open_timely": open_end_ns is not None and open_end_ns <= msg.due,
            "unsent": end_ns is None,
        }
    return output


def evaluate_contracts(
    rows: Dict[int, dict], config: E1Config
) -> dict:
    """Compute full-denominator delivery, mixed periodic contracts, worst-flow, and burst metrics."""
    contract = config.contract
    by_flow: Dict[str, dict] = {}
    by_gateway: Dict[str, dict] = {}

    for kind in CLASSES:
        flow_rows = [r for r in rows.values() if r["flow"] == kind]
        flow_rows.sort(key=lambda r: (r["born_ns"], r["id"]))
        gen = len(flow_rows)
        timely = sum(1 for r in flow_rows if r["timely"])
        open_timely = sum(1 for r in flow_rows if r["open_timely"])
        unsent = sum(1 for r in flow_rows if r["unsent"])
        delays = [r["end_ns"] - r["born_ns"] for r in flow_rows if r["end_ns"] is not None]
        by_flow[kind] = {
            "generated": gen,
            "timely": timely,
            "timely_rate": timely / gen if gen else 1.0,
            "open_timely": open_timely,
            "unsent": unsent,
            "max_delay_ns": max(delays) if delays else None,
        }

    # Per-gateway periodic contract check & async worst-flow check
    mandatory_ok = True
    elastic_ok = True
    mandatory_misses = 0
    elastic_window_violations = 0
    worst_async_rate = 1.0
    worst_async_gw = 0

    for gw in range(config.gateways):
        p_rows = sorted(
            (r for r in rows.values() if r["gateway"] == gw and r["flow"] == "periodic"),
            key=lambda r: (r["born_ns"], r["id"]),
        )
        a_rows = sorted(
            (r for r in rows.values() if r["gateway"] == gw and r["flow"] == "async"),
            key=lambda r: (r["born_ns"], r["id"]),
        )
        p_gen = len(p_rows)
        p_timely = sum(1 for r in p_rows if r["timely"])
        p_outcomes = [int(r["timely"]) for r in p_rows]
        max_consec = 0
        cur = 0
        for ok in p_outcomes:
            cur = 0 if ok else cur + 1
            max_consec = max(max_consec, cur)

        # Sliding (m, k)-firm check
        m_win = contract.elastic_window_m
        k_req = contract.elastic_min_timely_k
        win_viols = 0
        if len(p_outcomes) >= m_win:
            for i in range(len(p_outcomes) - m_win + 1):
                if sum(p_outcomes[i : i + m_win]) < k_req:
                    win_viols += 1
        elif sum(p_outcomes) < max(0, len(p_outcomes) - (m_win - k_req)):
            win_viols += 1

        is_mand = contract.is_mandatory(gw)
        if is_mand:
            if p_timely < p_gen:
                mandatory_ok = False
                mandatory_misses += p_gen - p_timely
        else:
            if win_viols > 0:
                elastic_ok = False
                elastic_window_violations += win_viols

        a_gen = len(a_rows)
        a_timely = sum(1 for r in a_rows if r["timely"])
        a_rate = a_timely / a_gen if a_gen else 1.0
        if a_rate < worst_async_rate:
            worst_async_rate = a_rate
            worst_async_gw = gw

        by_gateway[str(gw)] = {
            "mandatory": is_mand,
            "periodic_generated": p_gen,
            "periodic_timely": p_timely,
            "periodic_max_consecutive_misses": max_consec,
            "periodic_window_violations": win_viols,
            "async_generated": a_gen,
            "async_timely": a_timely,
            "async_timely_rate": a_rate,
        }

    # Diagnostic subset: async messages whose [born, due] overlaps a 500 ms periodic wave
    offset = contract.first_wave_offset_ns
    burst_async_gen = 0
    burst_async_timely = 0
    for r in rows.values():
        if r["flow"] != "async":
            continue
        born = r["born_ns"]
        due = r["deadline_ns"]
        if due >= offset:
            w_idx = max(0, (born - offset) // PERIODIC_PERIOD_NS)
            overlaps = False
            for k in (w_idx, w_idx + 1):
                w_start = offset + k * PERIODIC_PERIOD_NS
                w_end = w_start + PERIODIC_TTL_NS
                if born < w_end and due > w_start:
                    overlaps = True
                    break
            if overlaps:
                burst_async_gen += 1
                if r["timely"]:
                    burst_async_timely += 1

    # Dual-recipient press state pairs (same gateway + same born_ns -> 2 destinations)
    pair_map: Dict[Tuple[int, int], List[bool]] = {}
    for r in rows.values():
        if r["flow"] == "async":
            pair_map.setdefault((r["gateway"], r["born_ns"]), []).append(r["timely"])
    pairs_total = len(pair_map)
    pairs_both_timely = sum(1 for flags in pair_map.values() if all(flags))

    return {
        "by_flow": by_flow,
        "by_gateway": by_gateway,
        "strict_all_periodic_met": by_flow["periodic"]["timely"] == by_flow["periodic"]["generated"],
        "mixed_contract_met": mandatory_ok and elastic_ok,
        "mandatory_periodic_met": mandatory_ok,
        "mandatory_periodic_misses": mandatory_misses,
        "elastic_window_met": elastic_ok,
        "elastic_window_violations": elastic_window_violations,
        "worst_async_gateway": worst_async_gw,
        "worst_async_rate": worst_async_rate,
        "async_pairs_total": pairs_total,
        "async_pairs_both_timely": pairs_both_timely,
        "burst_overlap_diagnostic": {
            "async_generated": burst_async_gen,
            "async_timely": burst_async_timely,
            "async_timely_rate": (
                burst_async_timely / burst_async_gen if burst_async_gen else 1.0
            ),
        },
    }


def run_simulation(
    records: Sequence[rw.Record],
    config: E1Config,
    policy: SchedulerPolicy,
    skip_idle: bool = True,
) -> Tuple[Dict[int, dict], dict]:
    """Run one complete, strictly causal simulation and return (message_endpoints, summary_info)."""
    source_batches = config.source_end_ns // PERIOD_NS
    end_batch = config.drain_end_ns // PERIOD_NS
    gateways = config.gateways
    profile = config.profile
    channel = WirelessChannel(profile, config.harq, gateways, end_batch + 4)
    data = HarqDataPlane(records, gateways)
    ledger = VQLedger(gateways, config.contract)

    # Event heap: (pub_ns, seq_tie, gw, kind, serial, value_tuple)
    reports: List[Tuple[int, int, int, str, int, tuple]] = []
    report_seq = 0

    costs = Counter()
    vq_stats = Counter()
    grant_totals = Counter()
    sr_totals = Counter()
    public_hash = hashlib.sha256(b"multistation-vq-e1-v1\n")

    batch = 0
    while batch < end_batch:
        cut = batch * PERIOD_NS
        ledger.sync_all(cut, config.harq.feedback_ns)

        # 1. Deliver strictly public reports (pub < cut)
        while reports and reports[0][0] < cut:
            pub, _, gw, kind, serial, val = heapq.heappop(reports)
            st = ledger.states[gw]
            if kind == "sr":
                sample_ns = val[0]
                st.observe_sr(pub, sample_ns, serial)
            elif kind == "ack":
                sample_ns, bsr_idx, delivered_bytes, decode_ready_ns = val
                st.observe_ack_bsr(
                    pub, sample_ns, serial, bsr_idx, delivered_bytes, decode_ready_ns
                )
            elif kind == "nack":
                sample_ns, failed_cap = val
                st.observe_nack(pub, sample_ns, serial, failed_cap)
            else:
                raise ValueError(f"unknown report kind {kind}")
            public_hash.update(f"R/{pub}/{gw}/{kind}/{serial}/{val}\n".encode())

        # 2. Release newly generated messages up to cut (private to UE DataPlane)
        data.release(cut)
        actual_active = any(data.has_any_pending_work(g) for g in range(gateways))
        first_candidates = ledger.active_gateways(2 * batch)

        # 3. Demonstrably idle jump (never exposes future timing to any policy)
        if skip_idle and not reports and not actual_active and not first_candidates and not ledger.has_inflight_at_cut():
            stop = min(end_batch, data.future[0].born // PERIOD_NS if data.future else end_batch)
            if stop > batch:
                if policy.is_fixed:
                    n_skip = stop - batch
                    costs["grants"] += 2 * n_skip
                    costs["empty_grants"] += 2 * n_skip
                    costs["PUSCH_PRB_symbols_granted"] += 2 * n_skip * 12 * profile.prbs
                    costs["empty_area"] += 2 * n_skip * 12 * profile.prbs
                    for gw, st in enumerate(ledger.states):
                        last = 2 * stop - 1 - (2 * stop - 1 - gw) % gateways
                        amount = (last - 2 * batch) // gateways + 1
                        if amount > 0:
                            grant_totals[gw] += amount
                            st.issued += amount
                            st.last_issue_ns = last // 2 * PERIOD_NS + POSITION_OFFSETS_NS[last % 2]
                batch = stop
                continue

        # 4. Record causal VQ carrier diagnostics during active source period
        if batch < source_batches:
            if first_candidates or ledger.has_inflight_at_cut():
                vq_stats["active_decision_batches"] += 1
                if ledger.has_inflight_at_cut():
                    vq_stats["batches_with_nonempty_inflight_vq"] += 1
                if ledger.has_retry_debt_at_cut():
                    vq_stats["batches_with_nonempty_retry_vq"] += 1
                if ledger.has_window_debt_at_cut():
                    vq_stats["batches_with_nonempty_window_vq"] += 1
            if len(first_candidates) >= 2:
                vq_stats["contested_2plus_batches"] += 1
            if len(first_candidates) >= 3:
                vq_stats["contested_3plus_batches"] += 1

        # 5. Select grants for U0 and U1 using ONLY causal ledger & public MCS
        assignments: List[Optional[int]] = []
        widths: List[int] = []
        grant_caps: List[int] = []
        serials: List[Optional[int]] = []

        for pos, offset in enumerate(POSITION_OFFSETS_NS):
            slot = 2 * batch + pos
            candidates = first_candidates if pos == 0 else ledger.active_gateways(slot)
            chosen = policy.select_gateway(
                batch, pos, cut, slot, candidates, ledger, channel, assignments
            )
            if not policy.is_fixed and chosen is not None and chosen not in candidates:
                raise ValueError(f"policy {policy.name} chose non-candidate gateway {chosen}")
            assignments.append(chosen)
            if chosen is None:
                widths.append(0)
                grant_caps.append(0)
                serials.append(None)
                continue

            pub_mcs = channel.public_mcs_at(chosen, batch)
            if config.use_min_width_arithmetic:
                est_bytes, kind = ledger.states[chosen].estimate()
                # If bare SR, grant minimum width capable of 1 async pair (2056 B)
                target = max(est_bytes, 2056) if kind == "sr" else est_bytes
                w = channel.min_width_for_bytes(pub_mcs, target)
                w = channel.min_canonical_width(pub_mcs, w)
            else:
                w = profile.prbs

            # Physical capacity achieved at actual slot MCS with scheduled PRB width w
            actual_mcs = channel.mcs_at(chosen, batch)
            actual_cap = channel.width_table(actual_mcs)[w]
            pub_cap = channel.width_table(pub_mcs)[w]
            start_ns = cut + offset
            fb_pub_ns = start_ns + SLOT_NS + config.harq.feedback_ns
            serial, _ = ledger.states[chosen].commit_grant(start_ns, pub_cap, fb_pub_ns)

            widths.append(w)
            grant_caps.append(actual_cap)
            serials.append(serial)
            grant_totals[chosen] += 1
            public_hash.update(f"G/{batch}/{pos}/{chosen}/{w}\n".encode())

        # 6. Execute physical U0 and U1 transmissions and enqueue causal reports
        for pos, offset in enumerate(POSITION_OFFSETS_NS):
            start_ns = cut + offset
            data.release(start_ns)
            gw = assignments[pos]
            if gw is None:
                continue
            w = widths[pos]
            area = 12 * w
            cap = grant_caps[pos]
            decode_ready_ns = start_ns + SLOT_NS + BASE_DECODE_DELAY_NS
            fb_pub_ns = start_ns + SLOT_NS + config.harq.feedback_ns

            used, ok, is_retx, attempt = data.transmit(
                gw, cap, batch, pos, start_ns, decode_ready_ns, fb_pub_ns, channel
            )
            costs["grants"] += 1
            costs["PUSCH_PRB_symbols_granted"] += area
            if is_retx:
                costs["harq_retx_grants"] += 1
            if used == 0:
                costs["empty_grants"] += 1
                costs["empty_area"] += area
                # Empty TB decoded cleanly -> ACK without piggybacked BSR
                report_seq += 1
                heapq.heappush(
                    reports,
                    (fb_pub_ns, report_seq, gw, "ack", serials[pos], (start_ns, None, 0, decode_ready_ns)),
                )
            elif ok:
                costs["nonempty_grants"] += 1
                costs["used_IP_B"] += used
                # Exact resource decomposition: minimum width for actual payload vs excess
                actual_mcs = channel.mcs_at(gw, batch)
                min_w = channel.min_width_for_bytes(actual_mcs, used, max_width=w)
                min_area = 12 * min_w
                costs["nonempty_minimum_area"] += min_area
                costs["nonempty_excess_area"] += area - min_area
                idx = bsr_index(sum(data.bytes[gw]), 5)
                report_seq += 1
                heapq.heappush(
                    reports,
                    (fb_pub_ns, report_seq, gw, "ack", serials[pos], (start_ns, idx, used, decode_ready_ns)),
                )
            else:
                # CRC decode failure: counts as failed TB (wireless area consumed, no payload delivered yet)
                costs["failed_grants"] += 1
                costs["failed_area"] += area
                pub_mcs = channel.public_mcs_at(gw, batch)
                pub_cap = channel.width_table(pub_mcs)[w]
                report_seq += 1
                heapq.heappush(
                    reports,
                    (fb_pub_ns, report_seq, gw, "nack", serials[pos], (start_ns, pub_cap)),
                )

        # 7. UE SR sampling after U1 packing (identical timing to replay_workcell_gateways.py)
        for gw in range(gateways):
            if data.has_ready_work(gw, cut + PERIOD_NS):
                report_seq += 1
                heapq.heappush(
                    reports,
                    (cut + PERIOD_NS, report_seq, gw, "sr", ledger.states[gw].issued, (cut + POSITION_OFFSETS_NS[1],)),
                )
                sr_totals[gw] += 1

        batch += 1

    # 8. Strict conservation assertions
    for k in (
        "grants",
        "nonempty_grants",
        "empty_grants",
        "failed_grants",
        "harq_retx_grants",
        "used_IP_B",
        "PUSCH_PRB_symbols_granted",
        "empty_area",
        "nonempty_minimum_area",
        "nonempty_excess_area",
        "failed_area",
    ):
        costs[k] += 0
    total_payload = sum(msg.radio_bytes for msg in records)
    unsent_bytes = data.total_unsent_bytes()
    assert costs["used_IP_B"] + unsent_bytes == total_payload, (
        f"byte conservation failed: delivered={costs['used_IP_B']} unsent={unsent_bytes} expected={total_payload}"
    )
    assert (
        costs["grants"]
        == costs["empty_grants"] + costs["nonempty_grants"] + costs["failed_grants"]
        == sum(grant_totals.values())
    )
    assert (
        costs["PUSCH_PRB_symbols_granted"]
        == costs["empty_area"]
        + costs["nonempty_minimum_area"]
        + costs["nonempty_excess_area"]
        + costs["failed_area"]
    )

    costs.update(
        {
            "all_batches_including_drain": end_batch,
            "available_positions": 2 * end_batch,
            "PUSCH_PRB_symbols_available": end_batch * 2 * 12 * profile.prbs,
            "CCE_charged": costs["grants"] * 4,
            "CCE_available": end_batch * 8,
            "PUCCH_SR_PRB_symbols_reserved": end_batch * gateways * 2,
            "positive_SR": sum(sr_totals.values()),
            "BSR_B_in_TB": 2 * costs["nonempty_grants"],
            "unsent_IP_B": unsent_bytes,
            "input_IP_B": total_payload,
        }
    )

    rows = _settle_endpoints(records, data.delivered_packets)
    metrics = evaluate_contracts(rows, config)
    info = {
        "policy": policy.name,
        "config": config.to_dict(),
        "TBS_B": profile.tbs_bytes,
        "IP_B_per_position": profile.ip_capacity_bytes,
        "public_trace_sha256": public_hash.hexdigest(),
        "costs": dict(costs),
        "vq_carrier": dict(vq_stats),
        "grants_by_gateway": dict(grant_totals),
        "positive_SR_by_gateway": dict(sr_totals),
        "metrics": metrics,
    }
    return rows, info
