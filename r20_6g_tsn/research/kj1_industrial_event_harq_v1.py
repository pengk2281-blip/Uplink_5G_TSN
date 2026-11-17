"""One dynamic event regrant on the frozen industrial calendar. Times are ns."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from types import SimpleNamespace

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air
from r20_6g_tsn.research import kj1_industrial_cross_batch_v1 as cross
from r20_6g_tsn.research.kj1_industrial_rules_v1 import two_batch_plan


@dataclass(frozen=True)
class Grant(air.Grant):
    retry: bool = False


@dataclass(frozen=True)
class Radio:
    seed: int
    first_failure: Fraction
    second_failure: Fraction

    def fails(self, ue, slot, attempt):
        rate = self.first_failure if attempt == 1 else self.second_failure
        key = f'industrial-event-harq-v1/{self.seed}/{ue}/{slot}/{attempt}'.encode()
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
        return value * rate.denominator < rate.numerator * (1 << 64)


def grant_menu(profile, cycle, fresh, retries, used, issued, ndi):
    # Different NDI values can give the same UE two legitimate choices.
    actions = []
    for retry, candidates in ((False, fresh), (True, retries)):
        for g in profile.next_grants(cycle, candidates, used, issued, ndi):
            actions.append(Grant(g.ue, g.slot, g.rb, g.width,
                                 ndi[g.ue] if retry else g.ndi, g.pid, retry))
    return tuple(actions)


def possible_head(req, start_us, minimum_gap):
    # The first SR can survive a change of head before TX. On a negative
    # report even an empty TX is possible; bounds are conditional on nonempty.
    high = req.high_us if req.low_us + minimum_gap > start_us else start_us
    low = max(req.low_us, start_us - 20000 + 1)
    if low <= high:
        return air.Request(req.first_us, low, high)
    return None


def timely_window(req, slot):
    end = air.wire_finish((slot // 2 + 1) * air.CYCLE + slot % 2 * air.SLOT, False)
    return end <= (req.high_us + 20000) * air.US


class State(cross.DecisionState):
    def __init__(self, profile, clock):
        super().__init__(profile, clock)
        self.retry_requests = {}
        self.history_digest = bytes(32)

    def _record(self, item):
        self.history_digest = hashlib.sha256(self.history_digest + repr(item).encode()).digest()

    def observe(self, tick, records):
        # Preserve event order: a newer SR must not be processed ahead of an
        # older delayed negative report, or swallowed by retry success.
        converted = []
        for ready, (kind, data) in records:
            if ready >= tick:
                raise ValueError('future HARQ observation')
            self._record((ready, kind, data))
            if kind == 'radio' and data[0] in air.EVENT_UES:
                ue, start, success = data
                g, original = self.committed[ue]
                if not g.retry and not success:
                    req = possible_head(original, start // air.US, self.profile.min_gap_us)
                    if req is not None:
                        self.retry_requests[ue] = req
                if g.retry and success:
                    # An empty-buffer regrant may have delivered a newer head.
                    # No payload generation timestamp is published to the gNB.
                    self.last_rx[ue] = ready // air.US
                    self.committed.pop(ue)
                    continue
            converted.append((ready, (kind, data)))
        super().observe(tick, converted)
        cycle = tick // air.CYCLE
        self.retry_requests = {u: req for u, req in self.retry_requests.items()
                               if timely_window(req, 2 * cycle)}

    def legal_actions(self):
        fresh = self.pending.keys() - self.committed.keys()
        actions = grant_menu(self.profile, self.tick // air.CYCLE, fresh, self.retry_requests,
                             self.used, self.issued, self.ndi)
        return tuple(g for g in actions if not g.retry or timely_window(self.retry_requests[g.ue], g.slot))

    def commit(self, g):
        if g not in self.legal_actions():
            raise ValueError('illegal HARQ decision')
        req = self.retry_requests.pop(g.ue) if g.retry else self.pending[g.ue]
        self.retry_requests.pop(g.ue, None)
        self.pending.pop(g.ue, None)
        self.committed[g.ue] = g, req
        self.used[g.slot % 2] += 1
        self.issued.add(g.ue)
        self.ndi[g.ue] = g.ndi
        self.last_issue_us[g.ue] = self.tick // air.US
        self._record(('grant', g))


class Runtime(cross.Runtime):
    def __init__(self, profile, messages, horizon, clock):
        super().__init__(profile, messages, horizon, clock)
        self.radio_model = None
        self.regrant_ready = {}
        self.attempts = []

    def submit(self, g, mode='new', rv=0):
        cutoff = self.tick - self.clock.freeze_us * air.US
        ready = {u for u, t in self.regrant_ready.items() if t < cutoff}
        legal = grant_menu(self.profile, self.tick // air.CYCLE, self._admissible(), ready,
                           self.used, self.issued, self.ndi)
        if g not in legal or g.control[0] != self.tick or mode != 'new' or rv != 0:
            raise ValueError('illegal radio submission')
        self._issue(g)
        self.regrant_ready.pop(g.ue, None)
        self.last_issue[g.ue] = self.tick
        self.outstanding[g.ue] = g.interval[1] + self.clock.notify_us * air.US

    def _transmit(self, now, g):
        if g.ue not in air.EVENT_UES:
            return super()._transmit(now, g)
        tx = self.tx[g.ue]
        q = tx.queues[1]
        if len(q) > 1:
            raise ValueError('multiple live event heads')
        if not g.retry:
            # A toggled grant retires the previous epoch even if the UE is
            # empty. A later same-NDI regrant cannot retrieve that stale TB.
            tx.buffers.pop(g.pid, None)
            self.rx.harq_seen.pop((g.ue, g.pid), None)
        old = tx.buffers.get(g.pid)
        if old is not None:
            pdu = tx.retransmit(g.pid, g.ndi, 2, self.profile.event_tbs, now)
            if old.raw != pdu.raw or old.private_refs != pdu.private_refs:
                raise ValueError('retransmitted bytes or identity changed')
        elif q:
            pdu = self._new_pdu(now, g, rv=2 if g.retry else 0)
        else:
            pdu = None
        cycle = g.slot // 2
        if g.retry:
            self.charge(cycle, 'regrant', 1)
            self.charge(cycle, 'tb_retry' if old else 'regrant_empty_buffer', 1)
        if pdu is None:
            self.charge(cycle, 'empty_dg', 1)
        else:
            self.charge(cycle, 'dg_actual_prb_symbols', g.width * 12)
        self.schedule(now + air.SLOT, 'radio', g.ue, (g, pdu))

    def _receive(self, now, g, pdu):
        if g.ue not in air.EVENT_UES:
            return super()._receive(now, g, pdu)
        msg = None if pdu is None else pdu.private_refs[0][0]
        round_no = 0 if msg is None else (1 if self.sent[msg] == g.slot else 2)
        ok = msg is not None and not self.radio_model.fails(g.ue, g.slot, round_no)
        self._publish_reception(now, g, pdu, ok)
        self.attempts.append((g.slot, g.ue, g.retry, g.pid, g.ndi, round_no,
                              None if msg is None else msg.seq, ok))
        if round_no:
            self.charge(g.slot // 2, f'round_{round_no}_{"ok" if ok else "fail"}', 1)
        if not ok and not g.retry:
            self.regrant_ready[g.ue] = now + self.clock.notify_us * air.US
        if ok or g.retry:
            self.tx[g.ue].buffers.pop(g.pid, None)


class Episode(cross.Episode):
    runtime_type = Runtime
    state_type = State

    def __init__(self, profile, messages, policy, clock, radio):
        super().__init__(profile, messages, policy, clock)
        self.runtime.radio_model = radio

    def step(self):
        super().step()
        if not self.complete:
            return
        # No new opportunity after the last batch. An existing CRC notice
        # may be exactly at HORIZON; a late frame may finish just beyond it.
        r = self.runtime
        while r.events:
            r.advance(r.events[0][0])
        drain = max(r.tick, max(r.outstanding.values(), default=0)) + 1
        self.port.horizon = drain
        r.advance(drain)
        self.public.observe(drain, self.port.drain())
        self.settle()
        # All generated deadlines precede HORIZON. End-of-source closes
        # ambiguous obligations, including a negative report on an empty UE.
        r.resource['terminal_retry_obligations'] = len(self.public.retry_requests)
        self.public.retry_requests.clear()
        r.regrant_ready.clear()
        if self.port.queue or r.events:
            raise ValueError('unfinished physical or notification tail')

    def result(self):
        journal = super().result()
        if self.public.retry_requests:
            raise ValueError('unsettled public retry obligation')
        # Terminal teardown of unused failed HARQ buffers after *all* original
        # deadlines. While running they remain until a new grant supersedes them.
        for ue in air.EVENT_UES:
            for pdu in self.runtime.tx[ue].buffers.values():
                if pdu.private_refs[0][0].due * air.US >= self.horizon:
                    raise ValueError('live HARQ data at teardown')
            self.runtime.tx[ue].buffers.clear()
        return journal


def plan(state, name):
    if name not in ('retry_first', 'lookahead'):
        raise ValueError(name)
    legal = state.legal_actions()
    if not legal:
        return ()
    retries = {g.ue for g in legal if g.retry}
    if not retries:
        return two_batch_plan(state, service_ties=True)
    # Only one PID per UE. When both a new SR and its older unfulfilled
    # regrant exist these two reference rules consider the older TB first.
    # The public environment still exposes both legal actions.
    chosen = tuple(g for g in legal if g.ue not in retries or g.retry)
    requests = {g.ue: (state.retry_requests if g.retry else state.pending)[g.ue] for g in chosen}
    view = SimpleNamespace(pending=requests, tick=state.tick, profile=state.profile,
                           last_rx=state.last_rx, legal_actions=lambda: chosen)
    return two_batch_plan(view, service_ties=True,
                          retry_priority=retries if name == 'retry_first' else (),
                          timely_only=retries)
