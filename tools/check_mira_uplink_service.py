"""Conditional two-terminal uplink and TSN service for the MIRA workcell audit.

Times are integer ns. A source update, a UDP/IP packet, a radio transport
block, and a VLAN Ethernet frame have separate identities and costs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import itertools
import json
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import MCS_TABLE_1, calculate_tbs
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_index, bsr_range


MS = 1_000_000
HEAT = 'heat'
MONITOR = 'monitor'
FLOWS = (HEAT, MONITOR)
UDP_IPV4 = 28
MTU_PAYLOAD = 1500 - UDP_IPV4
TB_HEAD = 16
PERIOD = 5 * MS
GROUP = 625_000
SLOT = 125_000
U0 = 3 * SLOT
U1 = 4 * SLOT
FEEDBACK = 500_000
HORIZON = 250 * MS
DRAIN_END = 600 * MS
ARTIFACT = Path(__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts/mira_uplink_service_v1_20261115'


@dataclass(frozen=True)
class Message:
    flow: str
    seq: int
    born: int
    size: int

    @property
    def key(self):
        return f'{self.flow}-{self.seq}'

    @property
    def due(self):
        return self.born + (10 if self.flow == HEAT else 100) * MS

    @property
    def radio_bytes(self):
        return self.size + UDP_IPV4 * ((self.size + MTU_PAYLOAD - 1) // MTU_PAYLOAD)


@dataclass(frozen=True)
class Packet:
    msg: Message
    index: int
    payload: int
    ready: int

    @property
    def wire_bytes(self):
        # MAC/VLAN/FCS, preamble, inter-frame gap and minimum Ethernet frame.
        return max(84, self.payload + UDP_IPV4 + 22 + 8 + 12)


@dataclass(frozen=True)
class Gate:
    cycle: int
    phase: int
    heat_width: int
    bps: int = 1_000_000_000

    def __post_init__(self):
        if self.cycle <= 0 or not 0 < self.heat_width < self.cycle or self.bps <= 0:
            raise ValueError('invalid egress window times or line rate')

    def duration(self, wire_bytes):
        return (wire_bytes * 8_000_000_000 + self.bps - 1) // self.bps

    def first_start(self, earliest, occupancy, flow):
        opening = self.phase if flow == HEAT else self.phase + self.heat_width
        width = self.heat_width if flow == HEAT else self.cycle - self.heat_width
        if occupancy > width:
            return None
        opening += ((earliest - opening) // self.cycle) * self.cycle
        if earliest + occupancy <= opening + width:
            return earliest
        return opening + self.cycle


def transmit_port(packets: Iterable[Packet], gate: Gate, mode: str):
    """Class FIFO, non-preemption. Thermal wins ties when both gates open.

    A whole frame including IFG fits before close. The application receives
    the final FCS bit; IFG keeps the port busy after that timestamp. A frame
    wider than its window permanently blocks only its class FIFO.
    """
    queues = {flow: deque() for flow in FLOWS}
    for packet in sorted(packets, key=lambda p: (p.ready, p.msg.seq, p.index)):
        queues[packet.msg.flow].append(packet)
    ends = {}
    free = 0
    while any(queues.values()):
        picks = []
        for priority, flow in enumerate(FLOWS):
            queue = queues[flow]
            if not queue:
                continue
            packet = queue[0]
            occupied = gate.duration(packet.wire_bytes)
            earliest = max(free, packet.ready)
            gated = mode == 'exclusive' or (mode == 'work_conserving' and flow == MONITOR)
            start = gate.first_start(earliest, occupied, flow) if gated else earliest
            if start is not None:
                picks.append((start, priority, flow, occupied))
        if not picks:
            break
        start, _, flow, occupied = min(picks)
        packet = queues[flow].popleft()
        ends[(packet.msg.key, packet.index)] = start + gate.duration(packet.wire_bytes - 12)
        free = start + occupied
    return ends


@dataclass
class Upload:
    msg: Message
    sent: int = 0
    packet_index: int = 0
    packet_sent: int = 0

    def send(self, capacity, ready, arrivals):
        """Consume packed IP bytes; release a packet only once its last byte is decoded."""
        initial = capacity
        while capacity and self.sent < self.msg.radio_bytes:
            payload = min(MTU_PAYLOAD, self.msg.size - self.packet_index * MTU_PAYLOAD)
            in_packet = UDP_IPV4 + payload
            taken = min(capacity, in_packet - self.packet_sent)
            self.sent += taken
            self.packet_sent += taken
            capacity -= taken
            if self.packet_sent == in_packet:
                arrivals.append(Packet(self.msg, self.packet_index, payload, ready))
                self.packet_index += 1
                self.packet_sent = 0
        return initial - capacity


def message_results(messages, packets):
    port = Gate(PERIOD, 0, 419_040)
    opened = transmit_port(packets, port, 'open')
    ends = {'open': opened}
    for phase in (0, PERIOD // 2):
        gate = Gate(PERIOD, phase, port.heat_width)
        for mode in ('exclusive', 'work_conserving'):
            ends[f'{mode}_{phase}'] = transmit_port(packets, gate, mode)
    radio_ready = {(p.msg.key, p.index): p.ready for p in packets}
    results = []
    for msg in messages:
        last = (msg.key, (msg.size - 1) // MTU_PAYLOAD)
        # Per-UE FIFO and per-class FIFO preserve per-message packet order.
        finishes = {label: table.get(last) for label, table in ends.items()}
        results.append({'id': msg.key, 'flow': msg.flow, 'born_ns': msg.born,
                        'due_ns': msg.due, 'application_B': msg.size,
                        'udp_packets': last[1] + 1, 'last_packet_at_port_ns': radio_ready.get(last),
                        'end_ns': finishes,
                        'timely': {k: t is not None and t < msg.due for k, t in finishes.items()}})
    return results


@dataclass(frozen=True)
class Condition:
    shape: str
    monitor_bytes: int
    phase: int
    mcs: int
    carriers: int

    @property
    def key(self):
        return f'{self.shape}-M{self.monitor_bytes}-phase{self.phase}-mcs{self.mcs}-cc{self.carriers}'

    @property
    def tbs(self):
        qm, rate = MCS_TABLE_1[self.mcs]
        return calculate_tbs(66 * 132, qm, rate)[0] // 8

    @property
    def max_heat(self):
        return Message(HEAT, 0, 0, 1000 if self.shape == 'low' else 50000).radio_bytes

    def sources(self):
        per_shape = {'low': (1000,), 'high': (50000,), 'alternating': (1000, 50000)}
        sizes = per_shape[self.shape]
        heat = [Message(HEAT, seq, seq * PERIOD, sizes[seq % len(sizes)]) for seq in range(50)]
        return heat + [Message(MONITOR, 0, 110 * MS + self.phase, self.monitor_bytes)]


def conditions():
    phases = [k * GROUP + delta for k in range(8) for delta in (0, U0)]
    for values in itertools.product(('low', 'high', 'alternating'), (1000, 8000), phases,
                                    (11, 18), (1, 4)):
        yield Condition(*values)


class ActualQueue:
    """Private data plane. Only transmitted SR/BSR values enter the public mirror."""

    def __init__(self, messages):
        self.future = deque(messages)
        self.ready = deque()
        self.buffer = 0

    def release(self, now):
        while self.future and self.future[0].born <= now:
            msg = self.future.popleft()
            self.ready.append(Upload(msg))
            self.buffer += msg.radio_bytes

    def send(self, capacity, ready_time, arrivals):
        work = min(capacity, self.buffer)
        todo = work
        while todo:
            head = self.ready[0]
            todo -= head.send(todo, ready_time, arrivals)
            if head.sent == head.msg.radio_bytes:
                self.ready.popleft()
        self.buffer -= work
        return work


@dataclass(frozen=True)
class Grant:
    start: int
    cc: int
    flow: str

    @property
    def mark(self):
        return self.start, self.cc


class PublicQueue:
    """Upper/lower byte bounds from SR, quantized post-LCP BSR and own commitments."""

    def __init__(self, flow, max_heat):
        self.flow = flow
        self.max_heat = max_heat
        self.mark = (-1, -1)
        self.lo = self.hi = 0
        self.raw_bsr = None
        self.first_grant = False
        self.grants = deque()
        self.sample_pub = None

    def observe(self, mark, kind, value, publication):
        if mark <= self.mark:
            return
        if kind == 'sr':
            # Positive SR conveys no second record/count/size; retain an outstanding
            # BSR obligation until its newer BSR/empty sample arrives.
            if not value or self.flow == HEAT or self.hi > 0:
                return
            self.lo, self.hi = 1, Message(MONITOR, 0, 0, 8000).radio_bytes
            self.raw_bsr, self.first_grant = None, True
        elif kind == 'bsr':
            self.lo, upper = bsr_range(value, 5)
            max_bytes = self.max_heat * 50 if self.flow == HEAT else Message(MONITOR, 0, 0, 8000).radio_bytes
            self.hi = min(upper if upper is not None else max_bytes, max_bytes)
            self.raw_bsr, self.first_grant = value, False
        else:
            raise ValueError(f'unsupported public record {kind}')
        self.mark, self.sample_pub = mark, publication
        while self.grants and self.grants[0].mark <= mark:
            self.grants.popleft()

    @staticmethod
    def heat_count(start, stop):
        # An advance reservation can use the public source cadence but no future size.
        hi = min(stop // PERIOD + 1, 50)
        lo = max(0, min(start // PERIOD + 1, 50))
        return max(0, hi - lo)

    def estimate(self, now, capacity):
        lo, hi = self.lo, self.hi
        since = self.mark[0]
        for grant in self.grants:
            if self.flow == HEAT:
                new = self.heat_count(since, grant.start)
                hi += new * self.max_heat
                lo += new * (1000 + UDP_IPV4)
            hi, lo = max(0, hi - capacity), max(0, lo - capacity)
            since = grant.start
        if self.flow == HEAT:
            new = self.heat_count(since, now)
            hi += new * self.max_heat
            lo += new * (1000 + UDP_IPV4)
        return lo, hi

    def snapshot(self, now, capacity):
        lo, hi = self.estimate(now, capacity)
        return {'sample_at_ns_cc': list(self.mark), 'sample_public_ns': self.sample_pub,
                'post_sample_bsr_index': self.raw_bsr, 'sample_source': (
                    'bsr' if self.raw_bsr is not None else 'first_sr' if self.first_grant else 'initial'),
                'last_sample_bounds_B': [self.lo, self.hi], 'current_bounds_B': [lo, hi],
                'issued_after_sample': [[g.start, g.cc] for g in self.grants]}


def physical_service(cond, method, force=None, inspect_grant=None):
    messages = cond.sources()
    tbs, carriers, max_heat = cond.tbs, cond.carriers, cond.max_heat
    capacity = tbs - TB_HEAD
    reserved = min(16 * carriers, (max_heat + capacity - 1) // capacity)
    actual = {f: ActualQueue([m for m in messages if m.flow == f]) for f in FLOWS}
    public = {f: PublicQueue(f, max_heat) for f in FLOWS}
    reports, packets, costs, conflict = [], [], Counter(), None
    inspected = None
    last_send = -1
    contested = 0
    digest = hashlib.sha256()
    public_digest = hashlib.sha256(f'DDSUU/{cond.mcs}/{carriers}/{max_heat}/{HORIZON}\n'.encode())
    for cut in range(0, DRAIN_END, GROUP):
        while reports and reports[0][0] < cut:
            pub, mark, flow, kind, value = heapq.heappop(reports)
            public[flow].observe(mark, kind, value, pub)
            public_digest.update(f'R/{pub}/{mark}/{flow}/{kind}/{value}\n'.encode())
        grants = []
        for u, offset in enumerate((U0, U1)):
            start = cut + offset
            for cc in range(carriers):
                _, h_hi = public[HEAT].estimate(start, capacity)
                _, m_hi = public[MONITOR].estimate(start, capacity)
                if public[MONITOR].first_grant and public[MONITOR].grants:
                    # Wait for the first size-bearing transmission even if the
                    # public maximum could occupy several more grants.
                    m_hi = 0
                m_old = public[MONITOR].raw_bsr is not None and public[MONITOR].raw_bsr > 0
                finishable = m_old and 0 < m_hi <= capacity
                choice = None
                reserved_here = (cut % PERIOD // GROUP * 2 + u) * carriers + cc < reserved
                if method == 'fixed' and cut < HORIZON:
                    choice = HEAT if reserved_here else (MONITOR if m_hi else None)
                else:
                    if h_hi and finishable:
                        contested += 1
                        if conflict is None:
                            conflict = {'cut_ns': cut, 'start_ns': start, 'cc': cc,
                                        'public_prefix_sha256': public_digest.hexdigest(),
                                        'heat': public[HEAT].snapshot(start, capacity),
                                        'monitor': public[MONITOR].snapshot(start, capacity)}
                    if h_hi and finishable and (method == 'finish' or force == (start, cc)):
                        choice = MONITOR
                    elif h_hi:
                        choice = HEAT
                    elif m_hi:
                        choice = MONITOR
                if inspect_grant == (start, cc):
                    inspected = {'cut_ns': cut, 'start_ns': start, 'cc': cc, 'flow': choice,
                                 'fixed_position': reserved_here and cut < HORIZON,
                                 'public_prefix_sha256': public_digest.hexdigest(),
                                 'heat': public[HEAT].snapshot(start, capacity),
                                 'monitor': public[MONITOR].snapshot(start, capacity)}
                if choice is not None:
                    grant = Grant(start, cc, choice)
                    grants.append(grant)
                    public[choice].grants.append(grant)
                    public_digest.update(f'G/{cut}/{start}/{cc}/{choice}\n'.encode())
        # All choices above use strictly prior publications, including when choosing
        # different UEs on simultaneous carriers. Only the UE can see this queue.
        for offset in (U0, U1):
            start = cut + offset
            for flow in FLOWS:
                actual[flow].release(start)
                if offset == U1 and actual[flow].buffer > 0:
                    costs[f'{flow}_positive_sr'] += 1
                    heapq.heappush(reports, (start + SLOT, (start, -1), flow, 'sr', 1))
            for grant in (g for g in grants if g.start == start):
                queue = actual[grant.flow]
                ready = start + SLOT + FEEDBACK
                work = queue.send(capacity, ready, packets)
                costs['grants'] += 1
                costs[f'{grant.flow}_grants'] += 1
                costs['air_ip_bytes'] += work
                if work:
                    costs['occupied_tbs_bytes'] += tbs
                    costs['nonempty'] += 1
                    idx = bsr_index(queue.buffer, 5)
                    heapq.heappush(reports, (ready, grant.mark, grant.flow, 'bsr', idx))
                else:
                    costs['empty'] += 1
                last_send = start
                digest.update(f'{start}/{grant.cc}/{grant.flow}/{work}\n'.encode())
        # Source end is common knowledge. All old grants are publicly resolved
        # after this quiet tail; the common SR/control budget still covers 600 ms.
        if cut >= HORIZON and cut > last_send + 3 * GROUP and not grants:
            if all(not queue.buffer and not queue.future for queue in actual.values()):
                break
    if any(q.buffer or q.future for q in actual.values()):
        raise RuntimeError(f'{cond.key} {method}: incomplete tail; unfinished bytes '
                           + str([(k, q.buffer) for k, q in actual.items()]))
    groups = DRAIN_END // GROUP
    for key in ('grants', 'heat_grants', 'monitor_grants', 'heat_positive_sr', 'monitor_positive_sr', 'nonempty', 'empty'):
        costs[key] += 0
    costs.update({'cce_used': costs['grants'] * 4, 'pusch_prb_symbols_reserved': costs['grants'] * 66 * 12,
                  'pusch_prb_symbols_nonempty': costs['nonempty'] * 66 * 12,
                  'cce_budget': groups * 8 * carriers, 'sr_prb_symbols': groups * 2 * 2,
                  'pdcch_prb_symbols_budget': groups * 24 * 2 * carriers,
                  'data_prb_symbols_budget': groups * 2 * 66 * 12 * carriers})
    assert costs['air_ip_bytes'] == sum(m.radio_bytes for m in messages)
    assert len(packets) == sum((m.size + MTU_PAYLOAD - 1) // MTU_PAYLOAD for m in messages)
    decision = {'first': conflict, 'count': contested, 'grant_trace_sha256': digest.hexdigest(),
                'last_grant_ns': last_send}
    if inspect_grant is not None:
        decision['inspected'] = inspected
    return message_results(messages, packets), dict(costs), decision


def run_condition(cond):
    results = {}
    for method in ('fixed', 'heat'):
        results[method] = physical_service(cond, method)
    first = results['heat'][2]['first']
    if first:
        results['finish'] = physical_service(cond, 'finish')
        results['fork'] = physical_service(cond, 'heat', (first['start_ns'], first['cc']))
        assert first == results['finish'][2]['first'] == results['fork'][2]['first']
    else:
        # Equality by induction: 'finish' has exactly the same action as 'heat'
        # until a conflict. No discretionary fallback or oracle data is inserted.
        results['finish'] = results['fork'] = results['heat']
    return cond, results


class JsonlOutput:
    def __init__(self, path):
        self.raw = path.open('wb')
        self.file = gzip.GzipFile(filename='', fileobj=self.raw, mode='wb', compresslevel=3, mtime=0)

    def write(self, row):
        self.file.write((json.dumps(row, ensure_ascii=True, separators=(',', ':')) + '\n').encode())

    def close(self):
        self.file.close()
        self.raw.close()


def differences(reference, alternative, timing):
    gains, losses = [], []
    for first, second in zip(reference, alternative):
        assert first['id'] == second['id']
        left, right = first['timely'][timing], second['timely'][timing]
        if left != right:
            (gains if right else losses).append(first['id'])
    return {'gained': gains, 'lost': losses}


def check_toys():
    gate = Gate(200_000, 0, 100_000)
    assert gate.first_start(90_000, 10_000, HEAT) == 90_000
    assert gate.first_start(90_001, 10_000, HEAT) == 200_000
    assert gate.first_start(99_999, 10_000, MONITOR) == 100_000
    assert gate.first_start(0, 110_000, HEAT) is None
    heat, monitor = Message(HEAT, 0, 0, 1000), Message(MONITOR, 0, 0, 1000)
    sample = [Packet(monitor, 0, 1000, 0), Packet(heat, 0, 1000, 1)]
    open_ends = transmit_port(sample, gate, 'open')
    assert open_ends[monitor.key, 0] == (1000 + 70 - 12) * 8
    assert open_ends[heat.key, 0] == (2 * (1000 + 70) - 12) * 8
    arrivals = []
    long = Message(HEAT, 42, 0, 50_000)
    upload = Upload(long)
    assert upload.send(1499, 10, arrivals) == 1499 and not arrivals
    assert upload.send(1500, 25, arrivals) == 1500 and len(arrivals) == 1
    upload.send(100_000, 30, arrivals)
    assert sum(p.payload for p in arrivals) == 50_000 and len(arrivals) == 34
    assert sum(p.wire_bytes for p in arrivals) * 8 == 419_040
    assert upload.sent == long.radio_bytes
    full_gate = Gate(PERIOD, 0, 419_040)
    at_once = [Packet(long, p.index, p.payload, 0) for p in arrivals]
    assert transmit_port(at_once, full_gate, 'exclusive')[long.key, 33] == 419_040 - 96
    assert Condition('low', 1000, 0, 11, 1).tbs == 1601
    assert Condition('low', 1000, 0, 18, 4).tbs == 2946
    assert len(list(conditions())) == 384
    obs = PublicQueue(MONITOR, 1028)
    obs.observe((0, -1), 'sr', True, 1)
    obs.grants.append(Grant(1, 0, MONITOR))
    obs.observe((2, -1), 'sr', True, 3)
    obs.observe((3, -1), 'sr', False, 4)
    assert obs.estimate(4, 1585) == (0, 8168 - 1585) and obs.first_grant and obs.grants
    obs.observe((1, 0), 'bsr', bsr_index(2000, 5), 4)
    assert obs.estimate(4, 1585) == bsr_range(bsr_index(2000, 5), 5)
    obs.grants.append(Grant(5, 0, MONITOR))
    assert 0 < obs.estimate(6, 1585)[1] <= 1585


def write_results(directory, workers):
    details = JsonlOutput(directory / 'replay_messages.jsonl.gz')
    paths = JsonlOutput(directory / 'replay_paths.jsonl.gz')
    totals, pair_counts, gate_changes, costs, forks = Counter(), Counter(), Counter(), Counter(), Counter()
    executor = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        jobs = executor.map(run_condition, conditions(), chunksize=2) if executor else map(run_condition, conditions())
        for cond, results in jobs:
            common = {'condition': cond.key, 'shape': cond.shape, 'monitor_bytes': cond.monitor_bytes,
                      'phase_ns': cond.phase, 'mcs': cond.mcs, 'carriers': cond.carriers}
            reference = results['heat'][0]
            for method, (rows, cost, decision) in results.items():
                ident = dict(common, policy=method)
                first = decision['first']
                if first is not None:
                    for flow in FLOWS:
                        assert first[flow]['sample_public_ns'] is None or first[flow]['sample_public_ns'] < first['cut_ns']
                for row in rows:
                    details.write(dict(ident, **row))
                    for label, ok in row['timely'].items():
                        totals[method, label, row['flow']] += ok
                        if label != 'open' and ok != row['timely']['open']:
                            gate_changes[method, label, row['flow'], 'gain' if ok else 'loss'] += 1
                pairs = {label: differences(reference, rows, label) for label in reference[0]['timely']}
                for label, pair in pairs.items():
                    for side, changed in pair.items():
                        for msg in changed:
                            pair_counts[method, label, msg.split('-', 1)[0], side] += 1
                for k, value in cost.items():
                    costs[method, k] += value
                forks[method, 'has_conflict'] += first is not None
                forks[method, 'n_contested'] += decision['count']
                paths.write(dict(ident, cost=cost, decision=decision, versus_heat=pairs))
    finally:
        if executor:
            executor.shutdown()
        paths.close()
        details.close()

    def flatten(c):
        return {'/'.join(map(str, k)): v for k, v in sorted(c.items())}

    summary = dict(n_conditions=384, per_policy_generated={'heat': 50 * 384, 'monitor': 384},
                   timely=flatten(totals), gate_vs_open=flatten(gate_changes),
                   vs_heat=flatten(pair_counts), costs=flatten(costs), conflicts=flatten(forks))
    (directory / 'replay_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


def run_all(workers):
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACT) as scratch:
        directory = Path(scratch)
        write_results(directory, workers)
        for artifact in directory.iterdir():
            artifact.replace(ARTIFACT / artifact.name)
    print(f'384 two-UE conditions and four scheduling paths per condition written to {ARTIFACT}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='run protocol and queue boundary checks only')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    check_toys()
    if not args.verify:
        run_all(args.workers)
