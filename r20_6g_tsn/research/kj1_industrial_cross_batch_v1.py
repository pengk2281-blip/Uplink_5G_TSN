"""Bounded timing diagnostic on the industrial K-J1 physical executor.

Physical transmission, decoding and egress are inherited. Cutoffs affect all
information; a separate notification lag applies only to the CRC/data outcome.
Neither is an estimate of a deployment distribution.
"""
from collections import Counter
from dataclasses import dataclass
import heapq
import itertools

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as base


@dataclass(frozen=True)
class Clock:
    name: str
    notify_us: int = 0
    freeze_us: int = 0


CLOCKS = (Clock('original'), Clock('crc_500', 500), Clock('crc_1000', 1000),
          Clock('freeze_500', freeze_us=500), Clock('freeze_1000', freeze_us=1000))


class Runtime(base.Runtime):
    def __init__(self, profile, messages, horizon, clock):
        super().__init__(profile, messages, horizon)
        self.clock = clock
        self.last_issue = {}
        self.outstanding = {}

    def _admissible(self):
        cutoff = self.tick - self.clock.freeze_us * base.US
        # SR sample(c) = c*5ms+4.5ms, receipt(c) = (c+1)*5ms.
        index = (cutoff - 1) // base.CYCLE - 1
        if not 0 <= index < len(self.trace):
            return set()
        sample = index * base.CYCLE + 4500 * base.US
        return {ue for ue in self.trace[index][1] if self.last_issue.get(ue, -1) < sample
                and self.outstanding.get(ue, -1) < cutoff}

    def submit(self, grant, mode='new', rv=0):
        legal = self.profile.next_grants(self.tick // base.CYCLE, self._admissible(),
                                         self.used, self.issued, self.ndi)
        self._submit(grant, mode, rv, legal)
        self.last_issue[grant.ue] = self.tick
        self.outstanding[grant.ue] = grant.interval[1] + self.clock.notify_us * base.US


class CausalPort:
    """Delay only publication, retaining each event's original physical time."""
    def __init__(self, runtime, horizon):
        self.runtime, self.horizon = runtime, horizon
        self.source = base.common.DeltaPort(runtime, submit_port=runtime)
        self.queue = []
        self.serial = itertools.count()

    def drain(self):
        r = self.runtime
        for observed, (kind, data) in self.source.drain():
            ready = observed + (r.clock.notify_us * base.US if kind == 'radio' else 0)
            heapq.heappush(self.queue, (ready, next(self.serial), kind, data))
        # Final call merely drains for accounting, without another decision.
        cutoff = r.tick if r.tick == self.horizon else r.tick - r.clock.freeze_us * base.US
        public = []
        while self.queue and self.queue[0][0] < cutoff:
            ready, _, kind, data = heapq.heappop(self.queue)
            public.append((ready, (kind, data)))
        return public

    def submit(self, grant):
        self.runtime.submit(grant)


class DecisionState(base.PublicState):
    def __init__(self, profile, clock):
        super().__init__(profile)
        self.clock = clock
        self.last_issue_us = {}
        self.pending_at_start = ()
        self.inflight_at_start = ()
        self.periodic_inflight_at_start = ()

    def observe(self, tick, records):
        super().observe(tick, records)
        # Existing physical PID cannot be reused while its result is pending.
        self.pending_at_start = tuple(sorted(self.pending))
        self.inflight_at_start = tuple(self.committed[u][0] for u in sorted(self.committed))
        cutoff = tick - self.clock.freeze_us * base.US
        cycle = tick // base.CYCLE
        previous = cycle - 1
        scheduled = []
        if previous >= 0:
            for lane in range(6):
                ue = (previous % 2) * 6 + lane
                born = previous * base.CYCLE
                slot = 2 * previous + lane // 3
                end = previous * base.CYCLE + (4500 + (slot % 2) * 500) * base.US
                if born < base.SOURCE_END * base.US and end + self.clock.notify_us * base.US >= cutoff:
                    scheduled.append(ue)
        self.periodic_inflight_at_start = tuple(scheduled)

    def _snapshot(self, sample, positives, suppressed):
        consumed = {ue for ue, issued in self.last_issue_us.items() if issued >= sample}
        super()._snapshot(sample, set(positives) - consumed, set(suppressed) | consumed)

    def commit(self, grant):
        super().commit(grant)
        self.last_issue_us[grant.ue] = self.tick // base.US

    def legal_actions(self):
        return self.profile.next_grants(self.tick // base.CYCLE, self.pending.keys() - self.committed.keys(),
                                        self.used, self.issued, self.ndi)


class Episode(base.Episode):
    runtime_type = Runtime
    state_type = DecisionState

    def __init__(self, profile, messages, policy, clock):
        self.runtime = self.runtime_type(profile, messages, base.HORIZON, clock)
        self.port = CausalPort(self.runtime, base.HORIZON)
        self.public = self.state_type(profile, clock)
        self.policy, self.horizon = policy, base.HORIZON
        self.points = range(base.CONTROL, base.HORIZON, base.CYCLE)
        self.index, self.complete = 0, False
        self.grant_log, self.journal = [], {}
        self.costs = Counter()
