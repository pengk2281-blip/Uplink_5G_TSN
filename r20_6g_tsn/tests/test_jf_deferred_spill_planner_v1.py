import unittest
from collections import Counter
from itertools import product

from r20_6g_tsn.research.jf_deferred_spill_planner_v1 import SpillPlanner
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import FRAME_NS, RBS, SLOT_NS, gateway_ingress_ns
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message, earliest_completion_ns


class PeakLoad:
    def reward(self, group, gap, scale):
        demand = (1, 1, 2, 3, 4, 3, 1, 1)
        offered = scale * sum(demand[group-gap:group+1])
        return min(3, offered)


class SpillPlannerTest(unittest.TestCase):
    def test_two_frames_match_exhaustive_schedules_and_replan(self):
        jobs = []
        for ue, frame in enumerate((0, 0, 0, 0, 1)):
            start = frame * FRAME_NS
            jobs.append(Message(str(ue), 'periodic', ue, start, start + 16_320,
                                start + 4 * FRAME_NS, 40))
        model = PeakLoad()
        planner = SpillPlanner(jobs, 2, model)
        opportunities = []
        for job in jobs:
            allowed = []
            for group in range(8):
                frame, slot = divmod(group, 4)
                if frame * FRAME_NS + slot * SLOT_NS >= job.ready_ns and earliest_completion_ns(
                    job, gateway_ingress_ns(frame, slot * RBS)) <= job.deadline_ns:
                    allowed.append(group)
            opportunities.append(allowed)
        layouts = {tuple(sorted(set(assignment))) for assignment in product(*opportunities)
                   if max(Counter(assignment).values()) <= 3}
        for scale in (0.1, 1.0, 3.0):
            def score(closed):
                gap, total = 0, 0
                for g in range(8):
                    if g in closed:
                        gap += 1
                    else:
                        total += round(1_000_000 * model.reward(g, gap, scale if g < 4 else 1.0))
                        gap = 0
                return (-len(closed), total)

            first, done, gap = planner.choose(0, 0, 0, scale)
            second, done, _ = planner.choose(1, done, gap)
            self.assertEqual(done, len(jobs))
            closed = {t // RBS for t in first} | {4 + t // RBS for t in second}
            self.assertEqual(score(closed), max(map(score, layouts)))
            self.assertEqual(len(closed), planner.minimum_groups)


if __name__ == '__main__':
    unittest.main()
