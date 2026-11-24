from functools import lru_cache
from itertools import product
from random import Random
import unittest

from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_generated_count_planner_v1 import CountPlanner
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import DATA_SLOTS, FRAME_NS, RBS
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message


def job(ue, frame):
    start = frame * FRAME_NS
    return Message(f"p:{ue}:{frame}", "periodic", ue, start, start + 16_320, start + 4 * FRAME_NS, 40)


def exhaustive_continuations(base, costs):
    """Independent full suffix, including paths that use more than the minimum budget."""
    slots = base.horizon * DATA_SLOTS

    @lru_cache(None)
    def visit(group, served):
        if group == slots:
            return (0, 0, ()) if served == len(base.jobs) else None
        if served < len(base.jobs) and group > base._right[served]:
            return None
        f, s = divmod(group, DATA_SLOTS)
        options = []
        for take in range(min(3, len(base.jobs) - served) + 1):
            if take and group < base._left[served + take - 1]:
                break
            future = visit(group + 1, served + take)
            if future is not None:
                n, price, path = future
                preferred = base._suffix[group][served].take
                options.append(((n + (take > 0), price + costs[f][s] * bool(take),
                                 take != preferred, -take), (take,) + path))
        if options:
            score, path = min(options)
            return score[0], score[1], path
        return None

    return visit


class CountPlannerTest(unittest.TestCase):
    def test_coalescing_window_and_local_tie_rules_match_full_suffix(self):
        rng = Random(1693)
        reference = [[2, 4, 3, 1] for _ in range(9)]
        jobs = [job(i, f) for i, f in enumerate((0, 0, 1, 1, 5, 5))]
        base = BudgetPlanner(jobs, len(reference), reference)
        planner = CountPlanner(base)
        self.assertLess(planner.end_frame(0, 0), base.horizon)
        for costs in [reference, [[1] * 4 for _ in reference]] + [
                [[rng.randrange(4) for _ in range(4)] for _ in reference] for _ in range(6)]:
            exhaustive = exhaustive_continuations(base, costs)
            for frame in range(base.horizon):
                for served, opt in base._suffix[frame * DATA_SLOTS].items():
                    n, _, path = exhaustive(frame * DATA_SLOTS, served)
                    self.assertEqual(opt.groups, n)
                    end = planner.end_frame(frame, served)
                    grants, after = planner.choose_frame(frame, served, costs[frame:end])
                    counts = tuple(sum(tile // RBS == slot for tile in grants) for slot in range(DATA_SLOTS))
                    self.assertEqual(path[:DATA_SLOTS], counts)
                    self.assertEqual(after, served + sum(counts))
                    if costs == reference:
                        self.assertEqual((grants, after), base.choose_frame(frame, served))

    def test_flexibility_of_group_count_and_message_count_within_first_frame(self):
        costs = [[1] * 4 for _ in range(5)]
        base = BudgetPlanner([job(i, 0) for i in range(5)], len(costs), costs)
        planner = CountPlanner(base)
        for frame in range(base.horizon):
            start = frame * DATA_SLOTS
            for served, optimum in base._suffix[start].items():
                menu = set()
                for takes in product(range(4), repeat=DATA_SLOTS):
                    n = served
                    for slot, take in enumerate(takes):
                        ids = range(n, n + take)
                        if (n + take > len(base.jobs) or
                                any(not base._left[i] <= start + slot <= base._right[i] for i in ids)):
                            break
                        n += take
                    else:
                        suffix = base._suffix[start + DATA_SLOTS].get(n)
                        groups = sum(bool(take) for take in takes)
                        if suffix and suffix.groups + groups == optimum.groups:
                            menu.add((groups, n))
                self.assertEqual(planner.can_change_count(frame, served), len({n for _, n in menu}) > 1)
                self.assertEqual(planner.can_change_group_count(frame, served), len({g for g, _ in menu}) > 1)
        self.assertTrue(planner.can_change_group_count(0, 0))
        self.assertFalse(planner.can_change_group_count(4, 5))
        with self.assertRaises(ValueError):
            planner.choose_frame(0, 0, [])


if __name__ == "__main__":
    unittest.main()
