"""Causal calendar and two-batch allocation for the polled-monitor successor.

All inputs originate at the public scheduler port. Future positions are projections
for requests that are already known. No new event arrivals are predicted.
"""
from dataclasses import dataclass
from itertools import product

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air
from r20_6g_tsn.research.kj1_polled_monitor_v1 import MONITORS, ordinary_finish


def _finish(ready_ns, earliest_ns, octets):
    return ordinary_finish(max(ready_ns, earliest_ns), octets)


def _timely_fraction(req, finish_ns):
    """Coverage of integer birth times in the public interval, not a posterior."""
    end_us = (finish_ns + air.US - 1) // air.US
    first = max(req.low_us, end_us - 20_000)
    return max(0, req.high_us - first + 1) / (req.high_us - req.low_us + 1)


@dataclass(frozen=True)
class Allocation:
    current: tuple
    monitors: tuple
    events: tuple
    current_value: float
    horizon_value: float


def _monitor_progress(state, ue):
    """Track one known poll generation, including a grant awaiting confirmation."""
    cutoff_us = state.tick // air.US - state.clock.freeze_us
    poll = state.profile.latest_release(ue, cutoff_us)
    if not 0 <= poll < air.SOURCE_END:
        return None, "outside_source"
    if state.last_monitor_rx.get(ue) == poll:
        return poll, "confirmed"
    commitment = state.committed.get(ue)
    if commitment is not None and commitment[1].low_us == poll:
        return poll, "in_flight"
    request = state.pending.get(ue)
    if request is not None and request.low_us == request.high_us == poll:
        return poll, "requested"
    return poll, "awaiting_request"


class Batch:
    def __init__(self, state):
        if state.issued:
            raise ValueError("evaluate both schedules at the start of a batch")
        legal = {grant.ue for grant in state.legal_actions()}
        self.state = state
        self.number = state.tick // air.CYCLE
        self.monitors = sorted(legal.intersection(MONITORS))
        self.monitor_progress = {ue: _monitor_progress(state, ue) for ue in MONITORS}
        self.events = sorted(legal.difference(MONITORS), key=self.edf_key)
        self.available = 51 - 3 * state.profile.state_width
        self.monitor_width = state.profile.monitor_width
        self.event_width = state.profile.event_width
        self.payload = state.profile.payload_bytes
        self.ready = tuple((self.number + i // 2 + 1) * air.CYCLE +
                           (i % 2) * air.SLOT for i in range(4))
        self.last = {u for u in self.monitors
                     if not any(self.monitor_fits(u, t, t) for t in self.ready[2:])}

    def edf_key(self, ue):
        req = self.state.pending[ue]
        return req.low_us, req.high_us, req.first_us, ue

    def monitor_fits(self, ue, ready, prior):
        end = _finish(ready, prior, self.payload)
        req = self.state.pending[ue]
        if req.low_us != req.high_us:
            raise ValueError("registered monitoring source requires known poll phase")
        return end < (req.low_us + self.state.profile.monitor_period_us) * air.US

    def evaluate(self, positions, count):
        monitor_plan = tuple((ue, pos) for ue, pos in zip(self.monitors, positions)
                             if pos >= 0)
        remaining = list(self.events)
        event_plan = []
        current_value = horizon_value = 0.0
        for pos in range(count):
            ready = self.ready[pos]
            gate_end = ready
            monitors = [ue for ue, idx in monitor_plan if idx == pos]
            room = self.available - len(monitors) * self.monitor_width
            if room < 0:
                return None
            # At MCS 7 an event is 15 PRB and a slot has 24 PRB after CG.
            if room >= self.event_width:
                end = _finish(ready, gate_end, 200)
                for ue in remaining:
                    coverage = _timely_fraction(self.state.pending[ue], end)
                    if coverage > 0:
                        event_plan.append((ue, pos))
                        horizon_value += coverage
                        if pos < 2:
                            current_value += coverage
                        gate_end = end
                        remaining.remove(ue)
                        break
            # At equal wireless-ready times, event UE IDs precede monitor IDs.
            for ue in monitors:
                if not self.monitor_fits(ue, ready, gate_end):
                    return None
                gate_end = _finish(ready, gate_end, self.payload)
        actions = sorted(monitor_plan + tuple(event_plan), key=lambda item: (item[1], item[0]))
        if any(sum(pos // 2 == batch for _, pos in actions) > 4
               for batch in range(count // 2)):
            return None
        current = tuple((ue, pos) for ue, pos in actions if pos < 2)
        return Allocation(current, monitor_plan, tuple(event_plan), current_value, horizon_value)

    def options(self, count, serviceable=None):
        choices = [range(-1, count) if serviceable is None or ue in serviceable else (-1,)
                   for ue in self.monitors]
        for positions in product(*choices):
            plan = self.evaluate(positions, count)
            if plan is not None:
                yield plan

    def baseline(self, literal=False):
        def score(plan):
            served = {ue for ue, _ in plan.monitors}
            paired = len(served) == 2 and plan.monitors[0][1] == plan.monitors[1][1]
            event_pack = (paired, len(plan.events)) if literal else (len(plan.events), paired)
            by_ue = dict(plan.events)
            edf_service = tuple(2 - by_ue[ue] if ue in by_ue else 0 for ue in self.events)
            return (len(self.last & served), event_pack, len(served), edf_service,
                    tuple(-pos for _, pos in plan.monitors))
        return max(self.options(2), key=score)

    def progress(self, baseline, monitor_constraint=None):
        prefer = baseline.current
        def score(plan):
            current_monitors = tuple((ue, pos) for ue, pos in plan.current if ue in MONITORS)
            return (len(plan.monitors), round(plan.horizon_value, 12),
                    round(plan.current_value, 12), plan.current == prefer,
                    len(current_monitors), tuple(-pos for _, pos in plan.events),
                    tuple(-pos for _, pos in plan.monitors))
        # The calendar creates an obligation, a grant commits it once, and
        # the public receive result settles it. Only an unpaid, uncommitted
        # obligation with a legal positive SR can earn another service credit.
        serviceable = {ue for ue, (_, stage) in self.monitor_progress.items()
                       if stage == "requested"}
        plans = self.options(4, serviceable)
        if monitor_constraint is not None:
            required = frozenset(monitor_constraint)
            plans = (p for p in plans if frozenset(a for a in p.current
                                                   if a[0] in MONITORS) == required)
        return max(plans, key=score)


def choose_batch(state, kind, monitor_constraint=None):
    batch = Batch(state)
    if kind in ("pair", "literal"):
        return batch.baseline(kind == "literal").current
    if kind == "progress":
        return batch.progress(batch.baseline(), monitor_constraint).current
    raise ValueError(kind)


class Rule:
    def __init__(self, kind, override=None):
        if kind not in ("pair", "progress", "literal"):
            raise ValueError(kind)
        self.kind = kind
        self.override = dict(override or {})
        self.decisions = {}
        self.trace = self.decisions
        self.batch_number = -1
        self.queue = ()
        self.index = 0

    def start_batch(self, state):
        batch = Batch(state)
        pair = batch.baseline()
        prog = batch.progress(pair)
        if self.kind == "literal":
            plan = batch.baseline(True).current
        else:
            plan = pair.current if self.kind == "pair" else prog.current
        self.batch_number = batch.number
        self.index = 0
        self.queue = tuple(map(tuple, self.override.get(batch.number, plan)))
        pair_mon = tuple(a for a in pair.current if a[0] in MONITORS)
        progress_mon = tuple(a for a in prog.current if a[0] in MONITORS)
        self.decisions[batch.number] = {
            "actions": self.queue, "pair": pair.current, "progress": prog.current,
            "pair_monitors": pair_mon, "progress_monitors": progress_mon,
            "last_chance": sorted(batch.last), "monitor_eligible": batch.monitors,
            "event_eligible": batch.events,
            "birth_bounds_us": {ue: (state.pending[ue].low_us, state.pending[ue].high_us)
                                for ue in batch.monitors + batch.events},
            "monitor_committed": sorted(u for u in state.committed if u in MONITORS),
            "monitor_last_rx": dict(state.last_monitor_rx),
            "monitor_status": batch.monitor_progress,
            "progress_projected_monitors": prog.monitors,
            "progress_projected_events": prog.events,
            "forced_pair_monitors": (batch.progress(pair, pair_mon).current
                                     if pair.current != prog.current else pair.current),
        }

    def choose(self, state):
        if state.tick // air.CYCLE != self.batch_number:
            self.start_batch(state)
        if self.index == len(self.queue):
            return None
        action = self.queue[self.index]
        for grant in state.legal_actions():
            if (grant.ue, grant.slot % 2) == action:
                self.index += 1
                return grant
        raise ValueError(("planned grant is unavailable", self.batch_number, action))
