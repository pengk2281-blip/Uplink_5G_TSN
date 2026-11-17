"""Ideal-reception industrial successor to K-J1. Runtime clocks use integer ns.

Only PublicState is passed to a controller. Traffic, decoded private identities
and both egress journals belong to the executor/evaluator.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
import itertools
import struct

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as common
from r20_6g_tsn.research import standard_nr_kj1_bearer_v1 as bearer
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import SOURCE_END, minimum_prbs

US = 1000
CYCLE = 5000 * US
SLOT = 500 * US
CONTROL = 500 * US
GATE_START = 500 * US
GATE_WIDTH = 10 * US
EVENT_UES = range(12, 24)
HORIZON = SOURCE_END * US + 5 * CYCLE


class RecoveryBoundary(RuntimeError):
    """This profile has no costed path after its registered SR boundary."""


@dataclass(frozen=True)
class Grant:
    ue: int
    slot: int
    rb: int
    width: int
    ndi: int
    pid: int = 0

    @property
    def control(self):
        return (self.slot // 2 * CYCLE + CONTROL,)

    @property
    def interval(self):
        start = self.slot // 2 * CYCLE + (4000 + self.slot % 2 * 500) * US
        return start, start + SLOT


@dataclass(frozen=True)
class Profile:
    state_width: int
    state_tbs: int
    event_width: int
    event_tbs: int
    min_gap_us: int
    max_gap_us: int

    @classmethod
    def create(cls, traffic, mcs):
        if traffic not in ('control', 'slow') or mcs not in (4, 7, 9):
            raise ValueError('unregistered industrial profile')
        gap = (20000, 50000) if traffic == 'control' else (200000, 800000)
        return cls(*minimum_prbs(mcs, 100), *minimum_prbs(mcs, 200), *gap)

    @property
    def lanes(self):
        return (51 - 3 * self.state_width) // self.event_width

    def next_grants(self, cycle, pending, used, issued, ndi):
        # Equal-frequency lanes have identical rate/timing in this profile.
        if len(issued) >= 4:
            return ()
        return tuple(Grant(ue, cycle * 2 + offset,
                           3 * self.state_width + used[offset] * self.event_width,
                           self.event_width, 1 - ndi.get(ue, 1))
                     for ue in sorted(pending) if ue not in issued
                     for offset in range(2) if used[offset] < self.lanes)


def wire_finish(earliest_ns, periodic, gated=True):
    duration = (100 + 70 if periodic else 200 + 70) * 8  # 1 Gb/s
    if not gated:
        return earliest_ns + duration
    base = earliest_ns - earliest_ns % CYCLE
    opening = base + GATE_START
    closing = opening + GATE_WIDTH
    if periodic:
        start = max(opening, earliest_ns)
        if start + duration > closing:
            start = opening + CYCLE
    elif opening <= earliest_ns < closing:
        start = closing
    else:
        next_open = opening if earliest_ns < opening else opening + CYCLE
        start = next_open + GATE_WIDTH if earliest_ns + duration > next_open else earliest_ns
    return start + duration


class Egress:
    def __init__(self):
        self.next_free = {True: 0, False: 0}
        self.open_free = 0
        self.gated, self.always_open = {}, {}

    def enqueue(self, ready, msg):
        if msg in self.gated:
            raise ValueError('duplicate decoded message at egress')
        periodic = msg.periodic
        end = wire_finish(max(ready, self.next_free[periodic]), periodic)
        self.next_free[periodic] = self.gated[msg] = end
        self.open_free = self.always_open[msg] = wire_finish(max(ready, self.open_free), periodic, False)


class IndustrialTx(bearer.UeBearer):
    sdu_octets = (128, 228)  # IPv4/UDP and application bytes


class IndustrialRx(bearer.RxBearer):
    sdu_octets = IndustrialTx.sdu_octets


def datagram(msg):
    """Deterministic IPv4/UDP record, including a valid IPv4 header checksum."""
    size = 100 if msg.periodic else 200
    payload = struct.pack('!HH', msg.ue, msg.seq) + bytes(size - 4)
    udp = struct.pack('!HHHH', 10000 + msg.ue, 20000, size + 8, 0)
    ip = struct.pack('!BBHHHBBHII', 0x45, 0, size + 28, msg.seq, 0, 64, 17, 0,
                     0x0A000001 + msg.ue, 0x0A0000FF)
    total = sum(struct.unpack('!10H', ip))
    while total >> 16:
        total = (total & 65535) + (total >> 16)
    return ip[:10] + struct.pack('!H', 65535 - total) + ip[12:] + udp + payload


@dataclass(frozen=True)
class Request:
    first_us: int
    low_us: int
    high_us: int


class PublicState:
    """A complete SR occasion reveals silent ungranted UEs under ideal reception."""
    def __init__(self, profile):
        self.profile = profile
        self.pending = {}
        self.committed = {}
        self.last_rx = {}
        self.last_birth_bound = {}
        self.silent_at = {}
        self.ndi = {}
        self.used = [0, 0]
        self.issued = set()
        self.tick = 0
        self.max_inflight_at_control = 0

    def observe(self, tick, records):
        for ready, (kind, data) in records:
            if ready >= tick:
                raise ValueError('future observation')
            if kind == 'radio':
                ue, start, success = data
                if ue not in EVENT_UES:
                    continue
                _, previous = self.committed.pop(ue)
                if success:
                    self.last_rx[ue] = ready // US
                    # A later live head can use this grant after the requested
                    # packet expires. Both possibilities have birth >= previous.low.
                    end = previous.high_us if previous.low_us + self.profile.min_gap_us > start // US else start // US
                    self.last_birth_bound[ue] = (previous.low_us, end)
                    self.silent_at[ue] = max(self.silent_at.get(ue, -1), start // US)
            else:
                sample, positives, suppressed = data
                self._snapshot(sample // US, positives, suppressed)
        self.tick = tick
        self.used = [0, 0]
        self.issued.clear()
        self.max_inflight_at_control = max(self.max_inflight_at_control, len(self.committed))

    def _snapshot(self, sample, positives, suppressed):
        result = {}
        for ue in EVENT_UES:
            if ue in suppressed:
                continue
            if ue not in positives:
                self.silent_at[ue] = sample
                continue
            low = max(0, self.silent_at.get(ue, -1) + 1, sample - 20000 + 1)
            high = sample
            lower = self.last_birth_bound.get(ue)
            if lower:
                low = max(low, lower[0] + self.profile.min_gap_us)
                if lower[0] + 2 * self.profile.min_gap_us > sample:
                    high = min(high, lower[1] + self.profile.max_gap_us)
            previous = self.pending.get(ue)
            if previous:
                low = max(low, previous.low_us)
                if previous.low_us + self.profile.min_gap_us > sample:
                    high = min(high, previous.high_us)
            if low > high:
                raise ValueError('inconsistent public request support')
            result[ue] = Request(previous.first_us if previous else sample, low, high)
        self.pending = result

    def legal_actions(self):
        return self.profile.next_grants(self.tick // CYCLE, self.pending,
                                        self.used, self.issued, self.ndi)

    def commit(self, grant):
        if grant not in self.legal_actions():
            raise ValueError('illegal public commitment')
        self.committed[grant.ue] = grant, self.pending.pop(grant.ue)
        self.used[grant.slot % 2] += 1
        self.issued.add(grant.ue)
        self.ndi[grant.ue] = grant.ndi


class Runtime:
    """Ordered UE events and independent admission checks. No policy access."""
    def __init__(self, profile, messages, horizon, failed=()):
        self.profile = profile
        self.tick = 0
        self.messages = tuple(messages)
        self.failed = frozenset(failed)  # only for deterministic technical fixtures
        self.tx = [IndustrialTx(ue, 0, skip_empty=True) for ue in range(24)]
        for tx in self.tx:
            tx.allowed_tbs = (profile.state_tbs, profile.event_tbs)
        self.rx = IndustrialRx(0)  # every grant is a whole SDU
        self.egress = Egress()
        self.events = []
        self.serial = itertools.count()
        self._public = []
        self.trace = []
        self.dg_rbs = []
        self.sr_heads = []  # private validation of public birth bounds
        self.positive = set()
        self.issued = {}
        self.ndi = {}
        self.used = [0, 0]
        self.run = Counter()
        self.max_run = 0
        self.sent, self.decoded = {}, {}
        self.endpoint_notices = []
        self.resource = Counter()
        self.batch_costs = defaultdict(Counter)
        streams = defaultdict(list)
        for msg in self.messages:
            if not (0 <= msg.ue < 24 and 0 <= msg.born < SOURCE_END and msg.due * US <= horizon):
                raise ValueError('invalid finite source')
            streams[msg.ue].append(msg)
            self.schedule(msg.born * US, 'birth', msg.ue, msg)
            self.schedule(msg.due * US, 'expire', msg.ue, msg)
        for ue, stream in streams.items():
            stream.sort()
            for index, msg in enumerate(stream):
                if msg.seq != index:
                    raise ValueError('duplicate or missing source sequence')
                if msg.periodic and msg.born != (ue // 6) * 5000 + index * 10000:
                    raise ValueError('source diverges from its configured grant calendar')
                if index and not msg.periodic:
                    gap = msg.born - stream[index - 1].born
                    if not profile.min_gap_us <= gap <= profile.max_gap_us:
                        raise ValueError('source violates public interarrival support')
        for cycle in range(horizon // CYCLE):
            base = cycle * CYCLE
            self.schedule(base + CONTROL, 'batch', 0, cycle)
            for index in range(6):
                ue = cycle % 2 * 6 + index
                slot = 2 * cycle + index // 3
                grant = Grant(ue, slot, index % 3 * profile.state_width, profile.state_width, cycle // 2 % 2)
                self.schedule(grant.interval[0], 'tx', ue, grant)
            self.schedule(base + 4500 * US, 'sample', 0, cycle)

    order = {'finish': -1, 'expire': 0, 'birth': 1, 'tx': 2, 'sample': 3, 'radio': 4,
             'sr': 5, 'egress': 6, 'batch': 7}

    def schedule(self, when, kind, ue, data):
        heapq.heappush(self.events, (when, self.order[kind], ue, next(self.serial), kind, data))

    def _ensure_live(self):
        if self.max_run > 16:
            raise RecoveryBoundary(f'SR run {self.max_run} at {self.tick} ns')

    def submit(self, grant, mode='new', rv=0):
        legal = self.profile.next_grants(self.tick // CYCLE, self.positive, self.used, self.issued, self.ndi)
        self._submit(grant, mode, rv, legal)

    def _submit(self, grant, mode, rv, legal):
        if mode != 'new' or rv != 0 or grant not in legal or self.tick != grant.control[0]:
            raise ValueError('unauthorized industrial DCI')
        self._issue(grant)

    def _issue(self, grant):
        self.issued[grant.ue] = grant
        self.dg_rbs.append(grant.rb)
        self.used[grant.slot % 2] += 1
        self.ndi[grant.ue] = grant.ndi
        cycle = self.tick // CYCLE
        self.charge(cycle, 'dci_cce', 4)
        self.charge(cycle, 'dg_reserved_prb_symbols', grant.width * 12)
        self.schedule(grant.interval[0], 'tx', grant.ue, grant)

    def charge(self, cycle, name, value):
        self.resource[name] += value
        self.batch_costs[cycle][name] += value

    def _transmit(self, now, grant):
        ue = grant.ue
        tx = self.tx[ue]
        periodic = ue < 12
        group = 0 if periodic else 1
        cycle = grant.slot // 2
        if periodic:
            self.charge(cycle, 'cg_reserved_prb_symbols', grant.width * 12)
        queue = tx.queues[group]
        if len(queue) > 1:
            raise ValueError('source exceeds one live message per UE')
        pdu = None
        if queue:
            pdu = self._new_pdu(now, grant)
            self.charge(cycle, 'cg_actual_prb_symbols' if periodic else 'dg_actual_prb_symbols', grant.width * 12)
        elif not periodic:
            self.charge(cycle, 'empty_dg', 1)
        self.schedule(now + SLOT, 'radio', ue, (grant, pdu))

    def _new_pdu(self, now, grant, rv=0):
        tx = self.tx[grant.ue]
        periodic = grant.ue < 12
        queue = tx.queues[0 if periodic else 1]
        msg = queue[0].token
        size = self.profile.state_tbs if periodic else self.profile.event_tbs
        pdu = tx.build_new(grant.pid, grant.ndi, size, now, rv, 'CG' if periodic else 'C')
        if len(pdu.private_refs) != 1 or queue or msg in self.sent:
            raise ValueError('full single transmission required')
        self.sent[msg] = grant.slot
        return pdu

    def _receive(self, now, grant, pdu):
        ok = pdu is not None and (grant.ue, grant.slot) not in self.failed
        self._publish_reception(now, grant, pdu, ok)
        # The process is released after this sole attempt. No same-NDI retry
        # is scheduled in the ideal profile, even in a forced-failure fixture.
        self.tx[grant.ue].buffers.pop(grant.pid, None)
        if not ok:
            self.rx.harq_seen.pop((grant.ue, grant.pid), None)

    def _publish_reception(self, now, grant, pdu, ok):
        result = self.rx.receive(grant.ue, grant.pid, grant.ndi, pdu, ok, now)
        if len(result.private_completed) != int(ok):
            raise ValueError('whole-packet receive mismatch')
        for row in result.private_completed:
            msg = row.token
            if row.application_bytes != datagram(msg) or msg in self.decoded:
                raise ValueError('decoded identity or bytes mismatch')
            self.decoded[msg] = now
            self.schedule(now + SLOT, 'egress', msg.ue, msg)
        if grant.ue in EVENT_UES or pdu is not None:
            self._public.append((now, ('radio', (grant.ue, grant.interval[0], ok))))

    def advance(self, stop):
        if stop < self.tick:
            raise ValueError('time reversal')
        while self.events and self.events[0][0] <= stop:
            now, _, ue, _, kind, data = heapq.heappop(self.events)
            self.tick = now
            if kind == 'birth':
                group = 0 if data.periodic else 1
                lcid, sn = self.tx[ue].enqueue(datagram(data), lcg=group, token=data,
                                               generation_tick=now, deadline_tick=data.due * US)
                self.rx.register(ue, lcid, sn, data, now, data.due * US)
            elif kind == 'expire':
                self.tx[ue].discard_unsubmitted(data)
                end = self.egress.gated.get(data)
                if end is None or end > now:
                    self.endpoint_notices.append((data, None, False))
            elif kind == 'batch':
                self.used = [0, 0]
                self.issued = {}
                self.charge(data, 'pdcch_reserved_cce', 16)
            elif kind == 'tx':
                self._transmit(now, data)
            elif kind == 'radio':
                self._receive(now, *data)
            elif kind == 'sample':
                active = tuple(u for u in EVENT_UES if u not in self.issued and self.tx[u].queues[1])
                self.sr_heads.append({u: self.tx[u].queues[1][0].token for u in active})
                self.charge(data, 'sr_reserved_prb_symbols', 24)
                self.charge(data, 'positive_sr', len(active))
                self.run = Counter({u: self.run[u] + 1 for u in active})
                self.max_run = max(self.max_run, max(self.run.values(), default=0))
                self._ensure_live()
                self.trace.append((tuple((u, g.slot) for u, g in self.issued.items()), active))
                self.schedule(now + SLOT, 'sr', 0, (now, active, tuple(self.issued)))
            elif kind == 'sr':
                self.positive = set(data[1])
                self._public.append((now, ('sr', data)))
            elif kind == 'egress':
                self.egress.enqueue(now, data)
                self.schedule(self.egress.gated[data], 'finish', ue, data)
            elif kind == 'finish':
                self.endpoint_notices.append((data, now, now <= data.due * US))
        self.tick = stop


class Episode(common.CommonEpisode):
    max_grants_per_control = 4

    def __init__(self, profile, messages, policy, *, horizon=HORIZON, failed=()):
        if horizon <= 0 or horizon % CYCLE:
            raise ValueError('whole-cycle finite horizon required')
        self.runtime = Runtime(profile, messages, horizon, failed)
        self.port = common.DeltaPort(self.runtime, submit_port=self.runtime)
        self.public = PublicState(profile)
        self.policy, self.horizon = policy, horizon
        self.points = range(CONTROL, horizon, CYCLE)
        self.index, self.complete = 0, False
        self.grant_log, self.journal = [], {}
        self.costs = Counter()

    def retire_intervals(self):
        # This calendar enforces disjoint intervals by construction.
        pass

    def settle(self):
        # Only elapsed finishes/deadlines are payable. A late physical finish
        # fills in the time of an already settled miss without changing it.
        for msg, end, timely in self.runtime.endpoint_notices:
            self.journal[msg] = end, timely
        self.runtime.endpoint_notices.clear()

    def result(self):
        if not self.complete or self.runtime.positive or self.public.committed:
            raise ValueError('incomplete finite episode')
        if set(self.runtime.messages) != set(self.journal):
            raise ValueError('incomplete original-deadline settlement')
        if set(self.runtime.decoded) != {m for m, (end, _) in self.journal.items() if end is not None}:
            raise ValueError('decoded frame still in gateway transit')
        return dict(self.journal)
