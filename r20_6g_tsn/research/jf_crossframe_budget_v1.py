"""Exact cross-frame allocation of protected groups using the public periodic calendar.

All jobs have equal packet sizes and agreeable release/deadline windows. As in
packed_calendar, jobs can therefore be served in release order. The state is
the next physical group and the number of jobs already served. A Bellman step
may open this group or protect it for up to three jobs. Its first objective
minimizes protected groups; its second minimizes the cost of closing them.
"""

from bisect import bisect_left, bisect_right
from operator import index
from typing import NamedTuple

from .jf_industrial_mixed_access_v1 import DATA_SLOTS, FRAME_NS, RBS, SLOT_NS, gateway_ingress_ns
from .jf_industrial_mixed_flow_v1 import FRAME_BYTES, WIRE_NS_PER_BIT, WIRE_OVERHEAD_BYTES, earliest_completion_ns
from .jf_periodic_public_packing_v1 import GROUP_CAPACITY


class _Choice(NamedTuple):
    groups: int
    cost: int
    take: int


def _frame_costs(values):
    costs = tuple(index(value) for value in values)
    if len(costs) != DATA_SLOTS:
        raise ValueError("expected costs for all four physical positions")
    return costs


class BudgetPlanner:
    def __init__(self, periodic_jobs, horizon, clock_costs):
        self.horizon = index(horizon)
        self.clock_costs = tuple(_frame_costs(row) for row in clock_costs)
        if self.horizon < 0 or len(self.clock_costs) != self.horizon:
            raise ValueError("clock costs must cover the entire horizon")
        self.jobs = tuple(sorted(periodic_jobs, key=lambda m: (m.ready_ns, m.deadline_ns, m.ue, m.mid)))
        if any(m.kind != "periodic" or m.payload_bytes != FRAME_BYTES for m in self.jobs):
            raise ValueError("planner accepts only public, fixed-size periodic updates")
        self._left, self._right = self._windows()

        size = self.horizon * DATA_SLOTS
        self._suffix = [{} for _ in range(size + 1)]
        self._suffix[size] = {len(self.jobs): _Choice(0, 0, 0)}
        for group in reversed(range(size)):
            frame, slot = divmod(group, DATA_SLOTS)
            self._suffix[group] = self._step(group, self.clock_costs[frame][slot], self._suffix[group + 1])
        if 0 not in self._suffix[0]:
            raise ValueError("no full-horizon timely arrangement exists")
        self.minimum_groups = self._suffix[0][0].groups

    def _windows(self):
        """Compute exact integer eligibility windows at the physical and PLC endpoints."""
        left, right = [], []
        if not self.jobs:
            return left, right
        starts, first_tails = [], []
        for frame in range(self.horizon):
            for slot in range(DATA_SLOTS):
                starts.append(frame * FRAME_NS + slot * SLOT_NS)
                ingress = gateway_ingress_ns(frame, slot * RBS)
                first_tails.append(earliest_completion_ns(self.jobs[0], ingress))
        wire_ns = (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT
        last_tails = [t + (GROUP_CAPACITY - 1) * wire_ns for t in first_tails]
        last_by_ue = {}
        for job in self.jobs:
            first = bisect_left(starts, job.ready_ns)
            last = bisect_right(last_tails, job.deadline_ns) - 1
            if (last < first or last != bisect_right(first_tails, job.deadline_ns) - 1
                    or (right and right[-1] > last) or last_by_ue.get(job.ue, -1) >= first):
                raise ValueError("expected agreeable windows, disjoint for consecutive updates of each UE")
            left.append(first)
            right.append(last)
            last_by_ue[job.ue] = last
        return left, right

    def _step(self, group, cost, suffix, clock_row=None):
        # Before group g, every job expiring before g must already be served,
        # and no job first becoming ready at g can already have been served.
        due = bisect_left(self._right, group)
        earlier = bisect_left(self._left, group)
        ready = bisect_right(self._left, group)
        row = {}
        for served in range(due, earlier + 1):
            preferred = clock_row[served].take if clock_row and served in clock_row else -1
            best = None
            for take in range(min(GROUP_CAPACITY, ready - served) + 1):
                rest = suffix.get(served + take)
                if rest is None:
                    continue
                groups = rest.groups + int(take > 0)
                total_cost = rest.cost + (cost if take else 0)
                score = (groups, total_cost, take != preferred, -take)
                if best is None or score < best:
                    best = score
                    row[served] = _Choice(groups, total_cost, take)
        return row

    def choose_frame(self, frame, served_count, current_costs=None):
        """Commit a whole frame at its freeze, retaining an optimal group-count suffix.

        Future frames are always evaluated at their public clock costs. A
        later freeze can revise its own forecast without increasing total
        protected groups: the primary Bellman objective is independent of cost.
        """
        if not 0 <= frame < self.horizon:
            raise ValueError("freeze outside planning horizon")
        begin = frame * DATA_SLOTS
        end = begin + DATA_SLOTS
        if served_count not in self._suffix[begin]:
            raise ValueError("prefix cannot finish all periodic deliveries")
        costs = self.clock_costs[frame] if current_costs is None else _frame_costs(current_costs)
        rows = self._suffix[begin:end]
        if costs != self.clock_costs[frame]:
            suffix = self._suffix[end]
            for slot in reversed(range(DATA_SLOTS)):
                group = begin + slot
                suffix = self._step(group, costs[slot], suffix, self._suffix[group])
                rows[slot] = suffix
        grants = {}
        for slot, row in enumerate(rows):
            take = row[served_count].take
            for rb, job in enumerate(self.jobs[served_count:served_count + take]):
                grants[slot * RBS + rb] = job.mid
            served_count += take
        return grants, served_count
