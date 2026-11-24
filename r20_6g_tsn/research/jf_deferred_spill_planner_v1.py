"""Place the minimum number of periodic groups while pricing deferred first access."""
from bisect import bisect_right
from functools import lru_cache
from math import isfinite

from .jf_crossframe_budget_v1 import BudgetPlanner
from .jf_industrial_mixed_access_v1 import DATA_SLOTS, RBS
from .jf_periodic_public_packing_v1 import GROUP_CAPACITY


# More than two whole frames of old nominal cohorts cannot be sent before
# their local 2 ms deadline. The load model also checks the exact slot times.
MAX_GAP = 2 * DATA_SLOTS


class SpillPlanner:
    """Finite-horizon Bellman table with the previous closure run in its state.

    The old physical planner supplies the admissible delivery windows and
    minimum remaining count of protected groups. Among all paths that attain
    that count we maximize modeled complete timely events. Each open slot earns
    the expected service for the cohorts that reach it after preceding closures.
    Online queries revise only the current four slots; future values stay fixed.
    """

    def __init__(self, jobs, horizon, model):
        budget = BudgetPlanner(jobs, horizon, [(0,) * DATA_SLOTS] * horizon)
        self.horizon = budget.horizon
        self.jobs = budget.jobs
        self.minimum_groups = budget.minimum_groups
        self.model = model
        size = self.horizon * DATA_SLOTS
        self._actions = [{} for _ in range(size)]
        self._takes = [{} for _ in range(size)]
        self._values = [{} for _ in range(size + 1)]
        self._values[size][len(self.jobs)] = (0,) * (MAX_GAP + 1)
        for g in reversed(range(size)):
            ready = bisect_right(budget._left, g)
            after = budget._suffix[g + 1]
            future = self._values[g + 1]
            rewards = [self._reward(g, gap, 1.0) for gap in range(MAX_GAP + 1)]
            for served, current in budget._suffix[g].items():
                # Descending order consistently resolves ties by making the
                # larger periodic commitment first, including static ties.
                actions = tuple(
                    take for take in reversed(range(min(GROUP_CAPACITY, ready - served) + 1))
                    if served + take in after and after[served + take].groups + (take > 0) == current.groups
                )
                self._actions[g][served] = actions
                values, takes = [], []
                for gap, reward in enumerate(rewards):
                    best = None
                    for take in actions:
                        if take:
                            value = future[served + take][min(MAX_GAP, gap + 1)]
                        else:
                            value = reward + future[served][0]
                        if best is None or value > best:
                            best, chosen = value, take
                    values.append(best)
                    takes.append(chosen)
                self._values[g][served] = tuple(values)
                self._takes[g][served] = bytes(takes)

    def _reward(self, group, gap, scale):
        # Count expected packets to 1e-6 before adding scores across a second.
        return round(1_000_000 * self.model.reward(group, min(group, gap), scale))

    def choose(self, frame, served, gap, scale=1.0):
        if not 0 <= frame < self.horizon or not 0 <= gap <= MAX_GAP:
            raise ValueError('invalid calendar frame or closure run')
        first = frame * DATA_SLOTS
        end = first + DATA_SLOTS
        if served not in self._values[first] or not isfinite(scale) or scale < 0:
            raise ValueError('invalid periodic prefix or load scale')
        if scale == 1.0:
            def choose_take(group, done, preceding):
                return self._takes[group][done][preceding]
        else:
            @lru_cache(maxsize=None)
            def reward(group, preceding):
                return self._reward(group, preceding, scale)

            @lru_cache(maxsize=None)
            def best(group, done, preceding):
                if group == end:
                    return self._values[end][done][preceding], 0
                winner = None
                for take in self._actions[group][done]:
                    if take:
                        value = best(group + 1, done + take, min(MAX_GAP, preceding + 1))[0]
                    else:
                        value = reward(group, preceding) + best(group + 1, done, 0)[0]
                    if winner is None or value > winner[0]:
                        winner = value, take
                return winner

            def choose_take(group, done, preceding):
                return best(group, done, preceding)[1]

        grants = {}
        for group in range(first, end):
            take = choose_take(group, served, gap)
            for rb, job in enumerate(self.jobs[served:served + take]):
                grants[(group - first) * RBS + rb] = job.mid
            served += take
            gap = min(MAX_GAP, gap + 1) if take else 0
        return grants, served, gap
