"""Reprice every relevant frame at the same information cutoff.

All minimum-group continuations from a given prefix eventually reach the
same served count at a frame boundary (at latest, the end of the episode).
After such a boundary the set of legal suffixes is identical for all first
actions. Its optimal cost is a common constant, even for a new cost profile.
"""

from bisect import bisect_right
from .jf_crossframe_budget_v1 import _frame_costs
from .jf_industrial_mixed_access_v1 import DATA_SLOTS, RBS
from .jf_periodic_public_packing_v1 import GROUP_CAPACITY


class CountPlanner:
    def __init__(self, planner):
        self.clock = planner
        self._next = []
        self._boundaries = {}
        for group, row in enumerate(planner._suffix[:-1]):
            ready = bisect_right(planner._left, group)
            following = planner._suffix[group + 1]
            options = {}
            for served, optimum in row.items():
                options[served] = tuple(
                    after for after in range(served, min(ready, served + GROUP_CAPACITY) + 1)
                    if after in following and following[after].groups + (after > served) == optimum.groups
                )
            self._next.append(options)

    def _boundary(self, frame, served):
        key = frame, served
        if key in self._boundaries:
            return self._boundaries[key]
        if not 0 <= frame < self.clock.horizon or served not in self._next[frame * DATA_SLOTS]:
            raise ValueError("invalid current frame or infeasible served prefix")

        reachable = {served}
        for next_frame in range(frame, self.clock.horizon):
            start = next_frame * DATA_SLOTS
            for transitions in self._next[start:start + DATA_SLOTS]:
                reachable = {after for before in reachable for after in transitions[before]}
            if next_frame == frame:
                different_counts = len(reachable) > 1
                # Every path to the same state used exactly starting minimum
                # groups minus its suffix minimum; compare suffix counts only.
                next_suffix = self.clock._suffix[start + DATA_SLOTS]
                different_group_counts = len({next_suffix[s].groups for s in reachable}) > 1
            if len(reachable) == 1:
                result = next_frame + 1, next(iter(reachable)), different_counts, different_group_counts
                self._boundaries[key] = result
                return result
        raise AssertionError("full-episode minimum-group continuations must coalesce")

    def end_frame(self, frame, served):
        """Exclusive first future frame boundary with one remaining job prefix."""
        return self._boundary(frame, served)[0]

    def can_change_count(self, frame, served):
        """Whether two legal minimum-budget plans end this frame at different job counts."""
        return self._boundary(frame, served)[2]

    def can_change_group_count(self, frame, served):
        """Whether minimum-budget schedules can change the number of protected groups in this frame."""
        return self._boundary(frame, served)[3]

    def choose_frame(self, frame, served, cost_rows):
        """Return this frame's grants and served count for cut-off-specific closure prices.

        Prices are indexed from frame through end_frame(frame, served)-1.
        The clock policy's original local take is preferred on exact score ties.
        """
        end, terminal_served, _, _ = self._boundary(frame, served)
        if len(cost_rows) != end - frame:
            raise ValueError("need prices for exactly the complete coalescence interval")
        prices = tuple(_frame_costs(row) for row in cost_rows)
        if prices == self.clock.clock_costs[frame:end]:
            return self.clock.choose_frame(frame, served)

        end_group = end * DATA_SLOTS
        first_group = frame * DATA_SLOTS
        # Terminal state is shared. Its stored clock cost is only an additive
        # constant. Restricting to this state retains every minimum-group path.
        suffix = {terminal_served: self.clock._suffix[end_group][terminal_served]}
        first_rows = {}
        for group in reversed(range(first_group, end_group)):
            row_offset, slot = divmod(group - first_group, DATA_SLOTS)
            suffix = self.clock._step(group, prices[row_offset][slot], suffix, self.clock._suffix[group])
            if row_offset == 0:
                first_rows[slot] = suffix
        if first_rows[0][served].groups != self.clock._suffix[first_group][served].groups:
            raise AssertionError("conditional plan changed the minimum group budget")
        grants = {}
        for slot in range(DATA_SLOTS):
            take = first_rows[slot][served].take
            for rb, job in enumerate(self.clock.jobs[served:served + take]):
                grants[slot * RBS + rb] = job.mid
            served += take
        return grants, served
