import unittest
from collections import Counter
from itertools import product

from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import DATA_SLOTS, FRAME_NS, RBS, SLOT_NS, gateway_ingress_ns
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message, cqf_settle, earliest_completion_ns


def make_job(ue, frame=0, lifetime=4):
    start = frame * FRAME_NS
    return Message(f"p:{ue}:{frame}", "periodic", ue, start, start + 16_320,
                   start + lifetime * FRAME_NS, 40)


class CrossframeBudgetTest(unittest.TestCase):
    def test_static_matches_exhaustive_identity_level_optimum_and_endpoint(self):
        # The exhaustive comparator can choose any job order, without the
        # planner's FIFO reduction or its suffix table.
        jobs = [make_job(ue) for ue in range(3)] + [make_job(3, 1), make_job(4, 1)]
        costs = [(6, 7, 8, 5), (4, 8, 1, 3)]
        planner = BudgetPlanner(jobs, 2, costs)
        flat_costs = [cost for row in costs for cost in row]
        legal_groups = []
        for job in jobs:
            choices = []
            for group in range(len(flat_costs)):
                frame, slot = divmod(group, DATA_SLOTS)
                if frame * FRAME_NS + slot * SLOT_NS < job.ready_ns:
                    continue
                if earliest_completion_ns(job, gateway_ingress_ns(frame, slot * RBS)) <= job.deadline_ns:
                    choices.append(group)
            legal_groups.append(choices)
        best = min((len(set(schedule)), sum(flat_costs[g] for g in set(schedule)))
                   for schedule in product(*legal_groups) if max(Counter(schedule).values()) <= 3)
        served = 0
        closed, arrivals = set(), []
        lookup = {j.mid: j for j in jobs}
        for f in range(2):
            grants, new = planner.choose_frame(f, served)
            self.assertEqual((grants, new), planner.choose_frame(f, served, costs[f]))
            for tile, mid in grants.items():
                closed.add(f * DATA_SLOTS + tile // RBS)
                arrivals.append((lookup[mid], gateway_ingress_ns(f, tile)))
            served = new
        self.assertEqual(set(lookup), {job.mid for job, _ in arrivals})
        self.assertTrue(all(v.on_time for v in cqf_settle(arrivals).values()))
        self.assertEqual(best, (planner.minimum_groups, sum(flat_costs[g] for g in closed)))
        self.assertEqual(best[0], len(closed))

    def test_replanning_repeatedly_releases_early_groups_but_keeps_last_group(self):
        jobs = [make_job(i) for i in range(3)]
        costs = [(1,) * 4, (2,) * 4, (3,) * 4, (0,) * 4]
        planner = BudgetPlanner(jobs, 4, costs)
        self.assertEqual(planner.minimum_groups, 1)
        first = planner.choose_frame(0, 0)
        self.assertEqual(first[1], 3)
        served = 0
        actions = []
        for frame in range(4):
            grants, served = planner.choose_frame(frame, served, (100,) * 4)
            actions.append(grants)
        self.assertEqual([len(grants) for grants in actions], [0, 0, 3, 0])
        self.assertEqual(len({tile // RBS for tile in actions[2]}), 1)
        self.assertEqual(served, 3)
        # The clock policy and its future values are unchanged by online queries.
        self.assertEqual(planner.choose_frame(0, 0), first)

    def test_impossible_deadline_and_private_event_are_rejected(self):
        with self.assertRaises(ValueError):
            BudgetPlanner([make_job(1, lifetime=1)], 2, [[0] * 4] * 2)
        event = Message("e:1:0", "event", 1, 0, 0, FRAME_NS * 2, 40)
        with self.assertRaises(ValueError):
            BudgetPlanner([event], 2, [[0] * 4] * 2)
