"""Finite AGV uplink comparison. Clock and receipt timestamps are in ns."""
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import heapq
import itertools
import random
import struct

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air
from r20_6g_tsn.research import standard_nr_kj1_bearer_v1 as mac
from r20_6g_tsn.research.kj1_industrial_event_harq_v1 import Radio
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import MCS_TABLE_1, calculate_tbs


MS = 1_000_000
SOURCE = 4000 * MS
HORIZON = SOURCE + 350 * MS
PROFILE = air.Profile.create('control', 7)
STATE_WIDTH = PROFILE.state_width
WIDTH = 51 - 3 * STATE_WIDTH
TBS = (0,) + tuple(calculate_tbs(132*w, *MCS_TABLE_1[7])[0] // 8 for w in range(1, WIDTH + 1))
KINDS = ('state', 'heartbeat', 'diagnostic')
PROBE = 64 + 28 + 3  # RLC SDU, including IPv4/UDP, PDCP and SDAP


@dataclass(frozen=True)
class Message:
    ue: int
    seq: int
    born: int
    size: int

    @property
    def kind(self):
        return {100: 'state', 64: 'heartbeat', 1450: 'diagnostic'}[self.size]

    @property
    def due(self):
        return self.born + (8 if self.size == 100 else 300) * MS


def source(seed, end=SOURCE):
    messages = []
    for ue in range(12):
        for seq, when in enumerate(range((ue // 6) * air.CYCLE, end, 2 * air.CYCLE)):
            messages.append(Message(ue, seq, when, 100))
        rng = random.Random(f'agv-report-grants-20261115/{seed}/{ue}')
        when = seq = 0
        while True:
            gap_us = round(20000 + 50000 * rng.paretovariate(1.2))
            when += gap_us * air.US
            if when >= end:
                break
            messages.append(Message(ue, seq, when, 1450 if rng.random() < .3 else 64))
            seq += 1
    return sorted(messages, key=lambda m: (m.born, m.ue, m.size))


def datagram(m):
    # Same IPv4/UDP format and addresses as the original fixed-size industrial bearer.
    payload = struct.pack('!HH', m.ue, m.seq) + bytes(m.size - 4)
    udp = struct.pack('!HHHH', 10000 + m.ue, 20000, m.size + 8, 0)
    ip = struct.pack('!BBHHHBBHII', 0x45, 0, m.size+28, m.seq, 0, 64, 17,
                     0, 0x0A000001+m.ue, 0x0A0000FF)
    total = sum(struct.unpack('!10H', ip))
    while total >> 16:
        total = (total & 65535) + (total >> 16)
    return ip[:10] + struct.pack('!H', 65535-total) + ip[12:] + udp + payload


class ReportBearer(mac.UeBearer):
    """The original UM6 encoder with the MAC 16-bit length field for larger TBs."""
    def enqueue_report(self, m):
        payload = datagram(m)
        self.sdu_octets = (128, len(payload))
        return self.enqueue(payload, lcg=1, token=m, generation_tick=m.born, deadline_tick=m.due)

    def build(self, now, width):
        if not self.queues[1]:
            return None
        space = TBS[width]
        regular = self.bsr_pending
        free = space - 2 * regular
        body = bytearray()
        while self.queues[1] and free >= 4:
            head = self.queues[1][0]
            needed = len(head.data) - head.offset + (3 if head.offset else 1)
            long_header = min(needed, free - 2) > 255 and free >= 259
            budget = free - (3 if long_header else 2)
            if not long_header:
                budget = min(255, budget)
            segment = self._take_rlc(1, budget, now)
            if segment is None:
                break
            raw, _ = segment
            header = (bytes((0x40 | mac.LCID_FOR_LCG[1],)) + len(raw).to_bytes(2, 'big')
                      if len(raw) > 255 else bytes((mac.LCID_FOR_LCG[1], len(raw))))
            body.extend(header + raw)
            free -= len(raw) + len(header)
        if regular or free >= 2:
            body.extend(mac._short_bsr(1, self.buffer_bytes()[1]))
            self.sr_pending = self.bsr_pending = False
        body.extend(mac._padding(space - len(body)))
        assert len(body) == space
        return bytes(body)

    def cg_bsr(self):
        amount = self.buffer_bytes()[1]
        if not amount and not self.bsr_pending:
            return None
        self.bsr_pending = self.sr_pending = False
        return mac._short_bsr(1, amount)


def cg_lane(ue, batch):
    return ue % 6 // 3 if ue // 6 == batch % 2 else -1


def finish_time(earliest, m, gated):
    if m.size == 100:
        return air.wire_finish(earliest, True, gated)
    duration = (m.size + 70) * 8
    if gated:
        opening = earliest - earliest % air.CYCLE + air.GATE_START
        if earliest >= opening + air.GATE_WIDTH:
            opening += air.CYCLE
        if earliest + duration > opening:
            earliest = opening + air.GATE_WIDTH
    return earliest + duration


def egress(arrivals, gated):
    tails = {}
    result = {}
    intervals = []
    for m, rx in sorted(arrivals.items(), key=lambda pair: (pair[1], pair[0].ue, pair[0].size, pair[0].seq)):
        key = gated and m.size == 100
        end = finish_time(max(rx + air.SLOT, tails.get(key, 0)), m, gated)
        tails[key] = result[m] = end
        intervals.append((end - (m.size+70)*8, end))
    intervals.sort()
    assert all(first[1] <= second[0] for first, second in zip(intervals, intervals[1:]))
    return result


# The only inputs below are public observations or the fixed calendar.
@dataclass(frozen=True)
class Job:
    ue: int
    volume: int
    since: int
    retry: int = 0  # original width for a released retry only


@dataclass(frozen=True)
class Choice:
    ue: int
    lane: int
    width: int
    retry: bool


@lru_cache(maxsize=None)
def width_for(volume, room):
    # Budget a continuing UM header, MAC length and a short BSR.
    return next((w for w in range(1, room + 1) if TBS[w] >= volume + 8), room)


def menu(jobs, batch, room, used):
    for ue, job in jobs.items():
        if ue in used:
            continue
        for lane in (0, 1):
            if cg_lane(ue, batch) == lane or room[lane] < (job.retry or 1):
                continue
            width = job.retry or width_for(job.volume, room[lane])
            yield Choice(ue, lane, width, bool(job.retry))


def greedy_order(a, jobs):
    j = jobs[a.ue]
    return (not a.retry, j.since, -min(j.volume, TBS[a.width]-8), a.ue, a.lane)


def fill(jobs, batch, room, used=()):
    used = set(used)
    room = list(room)
    actions = []
    while len(used) < 4:
        a = min(menu(jobs, batch, room, used), key=lambda g: greedy_order(g, jobs), default=None)
        if a is None:
            break
        actions.append(a)
        used.add(a.ue)
        room[a.lane] -= a.width
    return actions


def credit(j, a):
    return min(j.volume, TBS[a.width] - 8)


class Observer:
    def __init__(self, lag):
        self.lag = lag
        self.jobs = {}
        self.stamp = {}
        self.pending = {}
        self.retries = {}
        self.issued = {}
        self.original = {}
        self.receipts = []
        self.serial = itertools.count()

    def publish(self, ready, entry):
        heapq.heappush(self.receipts, (ready, next(self.serial), entry))

    def volume(self, ue, value, at):
        if at < self.stamp.get(ue, -1):
            return
        self.stamp[ue] = at
        if value:
            prior = self.jobs.get(ue)
            self.jobs[ue] = Job(ue, value, prior.since if prior else at)
        else:
            self.jobs.pop(ue, None)

    def observe(self, cutoff):
        while self.receipts and self.receipts[0][0] < cutoff:
            _, _, e = heapq.heappop(self.receipts)
            kind, ue, stamp, *args = e
            if kind == 'sr':
                if stamp > max(self.issued.get(ue, -1), self.stamp.get(ue, -1)) and ue not in self.jobs:
                    self.volume(ue, PROBE, stamp)
            elif kind == 'bsr':
                self.volume(ue, args[0], stamp)
            else:
                a, job, expected_ready = self.pending.pop(ue)
                ok, original, bsr, decoded_octets = args
                if expected_ready >= cutoff:
                    raise ValueError('premature process release')
                if ok:
                    if bsr is not None:
                        self.volume(ue, bsr, original)
                    elif original >= self.stamp.get(ue, -1):
                        old = self.jobs.get(ue, job)
                        self.volume(ue, max(0, old.volume - decoded_octets), original)
                elif not a.retry:
                    self.retries[ue] = Job(ue, job.volume, job.since, a.width)
                else:
                    self.volume(ue, 0, original)

    def ready(self):
        return {u: j for u, j in (self.jobs | self.retries).items() if u not in self.pending}

    def next_jobs(self, batch, current_jobs, actions):
        after = dict(current_jobs)
        for ue, (a, job, ready) in self.pending.items():
            if ready < (batch + 1) * air.CYCLE:
                # A more recent CG BSR already excludes the committed TB.
                tx = self.original[ue]
                if self.stamp.get(ue, -1) >= tx:
                    if ue in self.jobs:
                        after[ue] = self.jobs[ue]
                else:
                    left = max(0, job.volume - credit(job, a))
                    if left:
                        after[ue] = Job(ue, left, job.since)
        for a in actions:
            j = after.pop(a.ue)
            physical_end = air.Grant(a.ue, 2*batch+a.lane, 0, a.width, 0).interval[1]
            left = j.volume - credit(j, a)
            if a.retry and self.stamp.get(a.ue, -1) >= self.original[a.ue]:
                current = self.jobs.get(a.ue)
                left = current.volume if current else 0
            if left and physical_end + self.lag < (batch+1)*air.CYCLE:
                after[a.ue] = Job(a.ue, left, j.since)
        return after

    def choose(self, batch, lookahead):
        jobs = self.ready()
        first_pass = fill(jobs, batch, [WIDTH, WIDTH])
        if not lookahead or not first_pass:
            return first_pass
        # Try each legal first UE/slot, finish the batch with the same packing
        # rule, forecast the next one, then discard all speculative actions.
        best, best_key = first_pass, None
        for a in menu(jobs, batch, [WIDTH, WIDTH], set()):
            room = [WIDTH, WIDTH]
            room[a.lane] -= a.width
            actions = [a] + fill(jobs, batch, room, {a.ue})
            forecast = self.next_jobs(batch, jobs, actions)
            future = fill(forecast, batch + 1, [WIDTH, WIDTH])
            pairs = [(jobs[g.ue], g) for g in actions] + [(forecast[g.ue], g) for g in future]
            # Maximise feasible public demand served, then completions and
            # economical widths. No candidate receives an unseen arrival/CRC.
            key = (-sum(credit(j,g) for j,g in pairs),
                   -sum(credit(j,g) == j.volume for j,g in pairs),
                   sum(g.width for _,g in pairs), greedy_order(a, jobs))
            if best_key is None or key < best_key:
                best, best_key = actions, key
        return best


class RadioRun:
    def __init__(self, messages, seed, lag, lookahead):
        self.messages = messages
        self.radio = Radio(9_150_000 + seed, Fraction(7382, 82608), Fraction(1, 7380))
        self.public = Observer(lag)
        self.lookahead = lookahead
        self.tx = [ReportBearer(u, 0, skip_empty=True) for u in range(12)]
        self.rlc = [mac.RlcUmRx(5*MS) for _ in range(12)]
        self.births = deque(m for m in messages if m.size != 100)
        self.lookup = {(m.ue,m.seq): m for m in self.births}
        self.states = {(m.born//air.CYCLE,m.ue): m for m in messages if m.size == 100}
        self.harq = {}
        self.arrivals = {}
        self.cost = Counter()
        self.batches = []
        self.trace = []
        self.sr_runs = Counter()

    def births_through(self, when):
        while self.births and self.births[0].born <= when:
            m = self.births.popleft()
            self.tx[m.ue].enqueue_report(m)
        for tx in self.tx:
            expired = [x.token for x in tx.queues[1] if x.deadline_tick <= when and not x.offset]
            for m in expired:
                assert tx.discard_unsubmitted(m)

    def send_state(self, batch, ue, start, end):
        m = self.states.get((batch, ue))
        self.cost['cg_reserved'] += STATE_WIDTH * 12
        if m is None:
            return
        self.cost['cg_actual'] += STATE_WIDTH * 12
        self.arrivals[m] = end
        # The same short CE that a UE would otherwise put in a dynamic TB
        # fits in the configured TB after the entire periodic SDU.
        ce = self.tx[ue].cg_bsr()
        if ce:
            assert len(datagram(m)) + 3 + 1 + 2 + len(ce) <= PROFILE.state_tbs
            report = mac.public_bsr(mac.parse_mac(ce))[0]
            self.public.publish(end + self.public.lag, ('bsr', ue, start, report['upper_bytes']))
            self.cost['cg_bsr'] += 1

    def send_report(self, a, batch, rb, start, end):
        u = a.ue
        old = self.harq.pop(u, None)
        if old is not None and not a.retry:
            raise ValueError('unresolved HARQ TB replaced')
        if old is not None:
            raw, original, original_width = old
            assert a.retry and original_width == a.width
            attempt = 2
        else:
            raw, original, attempt = self.tx[u].build(start, a.width), start, 1
        ok = raw is not None and not self.radio.fails(u, 2*batch+a.lane, attempt)
        cost = self.cost
        locked = a.width * 12
        cost['reserved'] += locked
        cost['actual' if raw else 'empty'] += locked
        cost['dci_cce'] += 4
        cost['grants'] += 1
        cost['retry_grants'] += a.retry
        cost['retry_reserved'] += locked if a.retry else 0
        cost['true_retx_resources'] += locked if attempt == 2 else 0
        ranges, stats = [], []
        bsr, data_bytes = None, 0
        if raw:
            parts = mac.parse_mac(raw)
            for item in parts:
                if item.kind == 'padding':
                    cost['padding_bytes'] += 1 + len(item.payload)
                if item.kind != 'sdu':
                    continue
                s = mac.parse_um(item.payload)
                ranges.append([s.si, s.sn, s.offset, len(s.data)])
                data_bytes += len(s.data)
                if not ok:
                    continue
                data = self.rlc[u].receive(item.payload, end)
                if data is None:
                    continue
                assert data[0] & 0xf0 == 0x80 and data[2] == (0x80 | mac.QFI_FOR_LCG[1])
                ue, seq = struct.unpack('!HH', data[31:35])
                m = self.lookup[(ue, seq)]
                assert ue == u and data[3:] == datagram(m) and m not in self.arrivals
                self.arrivals[m] = end
                stats.append(seq)
            reports = mac.public_bsr(parts)
            if reports and ok:
                bsr = reports[0]['upper_bytes']
            if not ok and not a.retry:
                self.harq[u] = (raw, original, a.width)
        self.public.publish(end + self.public.lag,
                            ('radio', u, start, ok, original, bsr, data_bytes if ok else 0))
        self.trace.append((batch, a.lane, u, rb, a.width, int(a.retry), attempt, int(ok),
                           original, bsr, ranges, stats))

    def run(self, horizon=HORIZON):
        for batch in range(horizon // air.CYCLE):
            cutoff = batch * air.CYCLE
            self.public.observe(cutoff)
            jobs = self.public.ready()
            actions = self.public.choose(batch, self.lookahead)
            issued = {a.ue for a in actions}
            assert len(issued) == len(actions) <= 4
            width = [0, 0]
            allocations = []
            for a in actions:
                assert a.ue in jobs and a.ue not in self.public.pending
                assert cg_lane(a.ue, batch) != a.lane and 1 <= a.width <= WIDTH
                assert (self.public.retries.get(a.ue) is not None) == a.retry
                self.public.retries.pop(a.ue, None)
                g = air.Grant(a.ue, 2*batch+a.lane, 3*STATE_WIDTH + width[a.lane], a.width, 0)
                width[a.lane] += a.width
                assert width[a.lane] <= WIDTH and g.control == (cutoff+air.CONTROL,)
                start, end = g.interval
                if not a.retry:
                    self.public.original[a.ue] = start
                allocations.append((a, g.rb, start, end))
                self.public.pending[a.ue] = a, jobs[a.ue], end + self.public.lag
                self.public.issued[a.ue] = g.control[0]
            self.batches.append((width, sorted(issued),
                                 [[u,j.volume,j.retry] for u,j in sorted(jobs.items()) if u not in issued]))
            for lane in (0, 1):
                start, end = air.Grant(0, 2*batch+lane, 0, 1, 0).interval
                self.births_through(start)
                for u in range((batch%2)*6 + 3*lane, (batch%2)*6 + 3*lane + 3):
                    self.send_state(batch, u, start, end)
                for a, rb, tx, rx in allocations:
                    if a.lane == lane:
                        assert (start, end) == (tx, rx)
                        self.send_report(a, batch, rb, start, end)
                if lane == 1:
                    # Same 12 dedicated SR positions and level-sampled request as industrial K-J1.
                    positive = {u for u,t in enumerate(self.tx) if u not in issued and t.queues[1]}
                    self.cost['sr_reserved'] += 24
                    self.cost['positive_sr'] += len(positive)
                    self.sr_runs = Counter({u: self.sr_runs[u]+1 for u in positive})
                    streak = max(self.sr_runs.values(), default=0)
                    self.cost['max_sr_streak'] = max(self.cost['max_sr_streak'], streak)
                    if streak > 16:
                        raise air.RecoveryBoundary(f'SR recovery needed at batch {batch}')
                    for u in sorted(positive):
                        self.public.publish(end, ('sr', u, start))
        self.public.observe(horizon + self.public.lag + 1)
        assert not self.births and not self.public.pending and not self.public.receipts
        assert all(m.due <= horizon for m in self.messages)
        assert self.cost['reserved'] == self.cost['actual'] + self.cost['empty']
        assert self.cost['reserved'] == sum(sum(row[0])*12 for row in self.batches)
        assert self.cost['dci_cce'] == 4*len(self.trace)
        self.cost['terminal_queued'] = sum(len(t.queues[1]) for t in self.tx)
        self.cost['terminal_processes'] = len(self.harq) + len(self.public.retries)
        self.cost['terminal_unassembled'] = sum(len(e.parts) for e in self.rlc)
        return self
