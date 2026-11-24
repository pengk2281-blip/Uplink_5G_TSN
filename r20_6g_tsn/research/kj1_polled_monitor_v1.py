"""K-J1 ideal-reception calendar with two requested, refresh-limited gateways.

Time on the executor is in ns, released source messages and public request
intervals are in us. The controller sees only DecisionState. In the registered
mapping each 64-byte IPv4/UDP response contributes 36 payload bytes, giving a
72-byte application datagram and 100 bytes with its new IP/UDP header. Four
64-byte downlink polls per 20 ms are external traffic at the reference
interface. The UL model starts when both readings are ready and does not
simulate execution or airtime of those downlink polls.
"""
from collections import Counter
from dataclasses import dataclass
import heapq
import struct

from r20_6g_tsn.research import kj1_industrial_cross_batch_v1 as cross
from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import (
    Message, SOURCE_END, make_traffic, minimum_prbs,
)

MONITORS = (24, 25)
DYNAMIC = range(12, 26)
PERIOD_US = 20_000
CLOCK = cross.Clock("freeze_500", freeze_us=500)


@dataclass(frozen=True)
class Profile(air.Profile):
    payload_bytes: int
    phases_us: tuple
    monitor_width: int
    monitor_tbs: int
    monitor_period_us = PERIOD_US

    @classmethod
    def create(cls, payload_bytes=72, phases_us=(0, 0)):
        if not (8 <= payload_bytes <= 200 and payload_bytes % 2 == 0):
            raise ValueError("two equal fixed-length sensor records required")
        if len(phases_us) != 2 or any(not 0 <= phase < PERIOD_US for phase in phases_us):
            raise ValueError("specify one phase per gateway in microseconds")
        base = air.Profile.create("control", 7)
        monitor_width, monitor_tbs = minimum_prbs(7, payload_bytes)
        return cls(**vars(base), payload_bytes=payload_bytes, phases_us=tuple(phases_us),
                   monitor_width=monitor_width, monitor_tbs=monitor_tbs)

    def phase_us(self, ue):
        return self.phases_us[MONITORS.index(ue)]

    def latest_release(self, ue, at_us):
        phase = self.phase_us(ue)
        return phase + (at_us - phase) // PERIOD_US * PERIOD_US

    def width(self, ue):
        return self.monitor_width if ue in MONITORS else self.event_width

    def next_grants(self, cycle, pending, used, issued, ndi):
        if len(issued) >= 4:
            return ()
        # Identical MCS across the residual band, so equivalent frequency
        # translations share a canonical left-packed placement in each slot.
        return tuple(
            air.Grant(ue, 2 * cycle + offset, 3 * self.state_width + used[offset],
                      self.width(ue), 1 - ndi.get(ue, 1))
            for ue in sorted(pending) if ue not in issued
            for offset in (0, 1)
            if 3 * self.state_width + used[offset] + self.width(ue) <= 51
        )


def make_messages(seed, profile):
    critical, events = make_traffic("control", seed)
    monitors = [Message(ue, seq, at) for ue in MONITORS
                for seq, at in enumerate(range(profile.phase_us(ue), SOURCE_END, PERIOD_US))]
    return critical + events + monitors


def monitor_datagram(message, size):
    # Two opaque, fixed-size records keep their fixed port order. The
    # reproducible contents make checking complete reassembly possible.
    records = b"".join(struct.pack("!HH", message.ue * 2 + port, message.seq)
                       + bytes(size // 2 - 4) for port in (0, 1))
    udp = struct.pack("!HHHH", 10_000 + message.ue, 20_000, size + 8, 0)
    ip = struct.pack("!BBHHHBBHII", 0x45, 0, size + 28, message.seq, 0, 64, 17, 0,
                     0x0A000001 + message.ue, 0x0A0000FF)
    checksum = sum(struct.unpack("!10H", ip))
    while checksum >> 16:
        checksum = (checksum & 0xffff) + (checksum >> 16)
    return ip[:10] + struct.pack("!H", ~checksum & 0xffff) + ip[12:] + udp + records


def ordinary_finish(ready, payload_bytes, gated=True):
    duration = (payload_bytes + 70) * 8
    if not gated:
        return ready + duration
    opening = ready - ready % air.CYCLE + air.GATE_START
    closing = opening + air.GATE_WIDTH
    if opening <= ready < closing:
        ready = closing
    else:
        next_open = opening if ready < opening else opening + air.CYCLE
        if ready + duration > next_open:
            ready = next_open + air.GATE_WIDTH
    return ready + duration


class Egress(air.Egress):
    def __init__(self, profile):
        super().__init__()
        self.profile = profile

    def enqueue(self, ready, msg):
        if msg.ue not in MONITORS:
            return super().enqueue(ready, msg)
        if msg in self.gated:
            raise ValueError("duplicate monitor at egress")
        size = self.profile.payload_bytes
        self.next_free[False] = self.gated[msg] = ordinary_finish(max(ready, self.next_free[False]), size)
        self.open_free = self.always_open[msg] = ordinary_finish(max(ready, self.open_free), size, False)


class Runtime(cross.Runtime):
    def __init__(self, profile, messages, horizon, clock):
        messages = tuple(messages)
        super().__init__(profile, [m for m in messages if m.ue not in MONITORS], horizon, clock)
        self.messages = messages
        self.egress = Egress(profile)
        self.monitor_rx = air.IndustrialRx(0)
        self.monitor_rx.sdu_octets = (128, profile.payload_bytes + 28)
        for ue in MONITORS:
            tx = air.IndustrialTx(ue, 0, skip_empty=True)
            tx.sdu_octets = self.monitor_rx.sdu_octets
            tx.allowed_tbs = (profile.monitor_tbs,)
            self.tx.append(tx)
        monitors = set()
        for msg in messages:
            if msg.ue not in MONITORS:
                continue
            if (msg in monitors or not 0 <= msg.born < SOURCE_END
                    or msg.born != profile.phase_us(msg.ue) + msg.seq * PERIOD_US):
                raise ValueError("monitor source differs from public contract")
            monitors.add(msg)
            self.schedule(msg.born * air.US, "birth", msg.ue, msg)
            self.schedule(msg.due * air.US, "expire", msg.ue, msg)

    def _issue(self, grant):
        super()._issue(grant)
        self.used[grant.slot % 2] += grant.width - 1  # inherited counter charged one lane

    def _new_pdu(self, now, grant, rv=0):
        if grant.ue not in MONITORS:
            return super()._new_pdu(now, grant, rv)
        tx = self.tx[grant.ue]
        msg = tx.queues[1][0].token
        pdu = tx.build_new(grant.pid, grant.ndi, self.profile.monitor_tbs, now, rv, "C")
        if len(pdu.private_refs) != 1 or tx.queues[1] or msg in self.sent:
            raise ValueError("whole monitor datagram required")
        self.sent[msg] = grant.slot
        return pdu

    def _receive(self, now, grant, pdu):
        if grant.ue not in MONITORS:
            return super()._receive(now, grant, pdu)
        ok = pdu is not None
        result = self.monitor_rx.receive(grant.ue, grant.pid, grant.ndi, pdu, ok, now)
        if len(result.private_completed) != int(ok):
            raise ValueError("monitor reassembly mismatch")
        for row in result.private_completed:
            msg = row.token
            if msg in self.decoded or row.application_bytes != monitor_datagram(msg, self.profile.payload_bytes):
                raise ValueError("monitor identity or byte mismatch")
            self.decoded[msg] = now
            self.schedule(now + air.SLOT, "egress", msg.ue, msg)
        self._public.append((now, ("radio", (grant.ue, grant.interval[0], ok))))
        self.tx[grant.ue].buffers.pop(grant.pid, None)
        if not ok:
            self.monitor_rx.harq_seen.pop((grant.ue, grant.pid), None)

    def _sample(self, now, cycle):
        active = tuple(u for u in DYNAMIC if u not in self.issued and self.tx[u].queues[1])
        self.sr_heads.append({u: self.tx[u].queues[1][0].token for u in active})
        self.charge(cycle, "sr_reserved_prb_symbols", 2 * len(DYNAMIC))
        self.charge(cycle, "positive_sr", len(active))
        self.run = Counter({u: self.run[u] + 1 for u in active})
        self.max_run = max(self.max_run, max(self.run.values(), default=0))
        self._ensure_live()
        self.trace.append((tuple((u, g.slot) for u, g in self.issued.items()), active))
        self.schedule(now + air.SLOT, "sr", 0, (now, active, tuple(self.issued)))

    def advance(self, stop):
        if stop < self.tick:
            raise ValueError("time reversal")
        while self.events and self.events[0][0] <= stop:
            now, _, ue, _, kind, data = heapq.heappop(self.events)
            self.tick = now
            if kind == "birth":
                packet = monitor_datagram(data, self.profile.payload_bytes) if ue in MONITORS else air.datagram(data)
                lcid, sn = self.tx[ue].enqueue(packet, lcg=0 if data.periodic else 1, token=data,
                                               generation_tick=now, deadline_tick=data.due * air.US)
                receiver = self.monitor_rx if ue in MONITORS else self.rx
                receiver.register(ue, lcid, sn, data, now, data.due * air.US)
            elif kind == "expire":
                self.tx[ue].discard_unsubmitted(data)
                end = self.egress.gated.get(data)
                if end is None or end > now:
                    self.endpoint_notices.append((data, None, False))
            elif kind == "batch":
                self.used = [0, 0]
                self.issued = {}
                self.charge(data, "pdcch_reserved_cce", 16)
            elif kind == "tx":
                self._transmit(now, data)
            elif kind == "radio":
                self._receive(now, *data)
            elif kind == "sample":
                self._sample(now, data)
            elif kind == "sr":
                self.positive = set(data[1])
                self._public.append((now, ("sr", data)))
            elif kind == "egress":
                self.egress.enqueue(now, data)
                self.schedule(self.egress.gated[data], "finish", ue, data)
            elif kind == "finish":
                due = data.due * air.US
                self.endpoint_notices.append((data, now, now < due if ue in MONITORS else now <= due))
            else:
                raise ValueError(f"unknown event {kind}")
        self.tick = stop


class DecisionState(cross.DecisionState):
    def __init__(self, profile, clock):
        super().__init__(profile, clock)
        self.last_monitor_rx = {}

    def observe(self, tick, records):
        # The inherited state processes the original 24 streams. Monitor SRs
        # use their public poll phase to narrow the same positive SR to one
        # generation. A calendar release never creates an eligible grant.
        mon = {u: req for u, req in self.pending.items() if u in MONITORS}
        for ready, (kind, data) in records:
            if kind == "radio":
                ue, start, success = data
                if ue in MONITORS:
                    self.committed.pop(ue)
                    if success:
                        self.last_rx[ue] = ready // air.US
                        self.last_monitor_rx[ue] = self.profile.latest_release(ue, start // air.US)
            else:
                sample, positives, suppressed = data
                sample_us = sample // air.US
                updated = {}
                for ue in MONITORS:
                    if ue not in positives or ue in suppressed or self.last_issue_us.get(ue, -1) >= sample_us:
                        continue
                    born = self.profile.latest_release(ue, sample_us)
                    first = mon[ue].first_us if ue in mon and mon[ue].low_us == born else sample_us
                    updated[ue] = air.Request(first, born, born)
                mon = updated
        super().observe(tick, records)
        for ue in MONITORS:
            self.pending.pop(ue, None)
        self.pending.update(mon)
        self.pending_at_start = tuple(sorted(self.pending))

    def commit(self, grant):
        super().commit(grant)
        self.used[grant.slot % 2] += grant.width - 1


class Episode(cross.Episode):
    runtime_type = Runtime
    state_type = DecisionState

    def __init__(self, profile, messages, policy):
        super().__init__(profile, messages, policy, CLOCK)
