"""Costed common K-J1 executor for preconfigured and dynamically granted fresh state.

One PID per UE. A new dynamic state grant toggles the NDI from the last
issued grant for that UE, irrespective of skipped generations. Times are ns.
"""
from collections import defaultdict
from dataclasses import dataclass, replace

from r20_6g_tsn.research import kj1_industrial_event_harq_v1 as harq

air = harq.air


def flex_ues(batch):
    if not 0 <= batch * air.CYCLE < air.SOURCE_END * air.US:
        return ()
    first = (batch % 2) * 6
    return first + 2, first + 5


@dataclass(frozen=True)
class Profile(air.Profile):
    fixed: bool = True

    @classmethod
    def create(cls, traffic, mcs, *, fixed=True):
        if (traffic, mcs) != ('control', 7):
            raise ValueError('successor registered only for the industrial MCS 7 calendar')
        return replace(super().create(traffic, mcs), fixed=fixed)

    @property
    def configured_width(self):
        return (3 if self.fixed else 2) * self.state_width

    @property
    def lanes(self):
        return (51 - self.configured_width) // self.event_width


def grant_menu(profile, batch, occupied, issued, ndi, fresh, retries):
    if len(issued) >= 4:
        return ()
    actions = []
    periodic = () if profile.fixed else flex_ues(batch)
    for candidates, width, retry in ((periodic, profile.state_width, False),
                                     (fresh, profile.event_width, False),
                                     (retries, profile.event_width, True)):
        for ue in sorted(candidates):
            if ue in issued:
                continue
            flag = ndi[ue] if retry else 1 - ndi.get(ue, 1)
            for offset, rb in enumerate(occupied):
                if rb + width <= 51:
                    actions.append(harq.Grant(ue, 2 * batch + offset, rb, width, flag, retry=retry))
    return tuple(actions)


class Public(harq.State):
    def __init__(self, profile, clock):
        super().__init__(profile, clock)
        self.prbs_used = [profile.configured_width] * 2
        self.state_grants = {}
        self.state_crc = {}
        self.state_history = {}
        self.previous_timely = {}

    def observe(self, tick, records):
        cutoff = tick - self.clock.freeze_us * air.US
        batch = tick // air.CYCLE
        for ready, (kind, data) in records:
            if kind == 'radio' and data[0] < 12:
                ue, start, success = data
                source_batch = start // air.CYCLE
                self.state_crc[ue, source_batch] = (ready, success)
        super().observe(tick, records)
        self.prbs_used = [self.profile.configured_width] * 2
        # Previous-generation results from this group are available only from
        # its own grants/CRC and a known downstream bound. No private journal.
        self.previous_timely = {}
        prev = batch - 2
        if flex_ues(prev):
            for ue in range((prev % 2) * 6, (prev % 2) * 6 + 6):
                result = self.state_crc.get((ue, prev))
                if result is None:
                    if self.profile.fixed or ue not in flex_ues(prev) or (ue, prev) in self.state_grants:
                        continue  # An unobserved reception is unresolved.
                    timely = False  # Original deadline elapsed, no grant was issued.
                else:
                    ready, ok = result
                    if ready >= cutoff or prev * air.CYCLE + 5508160 >= cutoff:
                        continue
                    timely = ok
                self.state_history[ue, prev // 2] = timely
                self.previous_timely[ue] = timely
        # The parent constructs this list using an all-CG static calendar.
        # Replace it with the actually configured or previously issued grants.
        last = batch - 1
        waiting = []
        if flex_ues(last):
            for ue in range((last % 2) * 6, (last % 2) * 6 + 6):
                if not self.profile.fixed and ue in flex_ues(last) and (ue, last) not in self.state_grants:
                    continue
                if (ue, last) not in self.state_crc:
                    waiting.append(ue)
        self.periodic_inflight_at_start = tuple(waiting)

    def legal_actions(self):
        actions = grant_menu(self.profile, self.tick // air.CYCLE, self.prbs_used, self.issued,
                             self.ndi, self.pending.keys() - self.committed.keys(), self.retry_requests)
        return tuple(g for g in actions if not g.retry or harq.timely_window(self.retry_requests[g.ue], g.slot))

    def commit(self, g):
        if g.ue in air.EVENT_UES:
            super().commit(g)
        else:
            if g not in self.legal_actions():
                raise ValueError('invalid dynamic state grant')
            self.state_grants[g.ue, g.slot // 2] = g.slot
            self.used[g.slot % 2] += 1
            self.issued.add(g.ue)
            self.ndi[g.ue] = g.ndi
            self._record(('grant', g))
        self.prbs_used[g.slot % 2] += g.width


class Runtime(harq.Runtime):
    def __init__(self, profile, messages, horizon, clock):
        self.slot_grants = defaultdict(list)
        self.grants_by_batch = defaultdict(list)
        super().__init__(profile, messages, horizon, clock)

    def schedule(self, when, kind, ue, data):
        if kind == 'tx':
            if type(data) is air.Grant and not self.profile.fixed and ue % 3 == 2:
                return  # This periodic UE has no configured grant, including in the tail.
            if (data.rb < 0 or data.rb + data.width > 51 or
                    any(g.rb < data.rb + data.width and data.rb < g.rb + g.width
                        for g in self.slot_grants[data.slot])):
                raise ValueError('overlapping or out-of-carrier PRBs')
            self.slot_grants[data.slot].append(data)
        super().schedule(when, kind, ue, data)

    def submit(self, g, mode='new', rv=0):
        batch = self.tick // air.CYCLE
        cutoff = self.tick - self.clock.freeze_us * air.US
        ready = {u for u, t in self.regrant_ready.items() if t < cutoff}
        occupied = [sum(a.width for a in self.slot_grants[2 * batch + off]) for off in (0, 1)]
        legal = grant_menu(self.profile, batch, occupied, self.issued, self.ndi, self._admissible(), ready)
        if g not in legal or g.control[0] != self.tick or mode != 'new' or rv != 0:
            raise ValueError('illegal joint DCI')
        self._issue(g)
        self.grants_by_batch[batch].append(g)
        if g.ue in air.EVENT_UES:
            self.regrant_ready.pop(g.ue, None)
            self.last_issue[g.ue] = self.tick
            self.outstanding[g.ue] = g.interval[1] + self.clock.notify_us * air.US
        else:
            self.charge(batch, 'dg_state_reserved_prb_symbols', g.width * 12)

    def _transmit(self, now, g):
        if g.ue in air.EVENT_UES or type(g) is air.Grant:
            return super()._transmit(now, g)
        tx = self.tx[g.ue]
        q = tx.queues[0]
        if len(q) != 1 or q[0].token.born * air.US != (g.slot // 2) * air.CYCLE:
            raise ValueError('dynamic state grant must carry this generation')
        msg = q[0].token
        pdu = tx.apply_grant(g.pid, g.ndi, 0, self.profile.state_tbs, now, rnti='C')
        if pdu is None or len(pdu.private_refs) != 1 or q or msg in self.sent or pdu.origin_rnti != 'C':
            raise ValueError('invalid new C-RNTI state transport block')
        self.sent[msg] = g.slot
        self.charge(g.slot // 2, 'dg_actual_prb_symbols', g.width * 12)
        self.charge(g.slot // 2, 'dg_state_actual_prb_symbols', g.width * 12)
        self.schedule(now + air.SLOT, 'radio', g.ue, (g, pdu))

    def _publish_reception(self, now, grant, pdu, ok):
        super()._publish_reception(now, grant, pdu, ok)
        if grant.ue in air.EVENT_UES or pdu is not None:
            kind = 'event' if grant.ue in air.EVENT_UES else 'periodic'
            self.charge(grant.slot // 2, kind + '_crc_notifications', 1)
            self.charge(grant.slot // 2, 'crc_notification_wait_ns', self.clock.notify_us * air.US)


class Episode(harq.Episode):
    runtime_type = Runtime
    state_type = Public

    def result(self):
        journal = super().result()
        r = self.runtime
        grants = [g for group in r.grants_by_batch.values() for g in group]
        cost = r.resource
        if (len(grants) != len(self.grant_log) or cost['dci_cce'] != 4 * len(grants) or
                cost['dg_reserved_prb_symbols'] != 12 * sum(g.width for g in grants) or
                cost['dg_actual_prb_symbols'] != cost['dg_state_actual_prb_symbols'] +
                self.public.profile.event_width * 12 * sum(bool(event[5]) for event in r.attempts) or
                cost['periodic_crc_notifications'] != sum(m.periodic for m in r.sent) or
                cost['event_crc_notifications'] != len(r.attempts)):
            raise ValueError('unreconciled dynamic grant, feedback, or PRB costs')
        for m, (_, timely) in journal.items():
            if m.periodic and self.public.state_history.get((m.ue, m.seq)) != timely:
                raise ValueError('public periodic outcome and original-deadline settlement differ')
        return journal
