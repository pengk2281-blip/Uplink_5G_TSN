import unittest
from unittest.mock import patch

from r20_6g_tsn.research import jf_crossframe_evaluation_v1 as evaluator
from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message
from tools.account_jf_periodic_protection import coverage_check


class IsolatedCalendarEvaluationTests(unittest.TestCase):
    def test_faded_update_does_not_reach_plc_or_delay_another_periodic_update(self):
        jobs = [Message(f"p{i}", "periodic", i, 0, 16_320, 4_000_000, 40) for i in range(2)]
        calendar = [{4: "p0", 5: "p1"}, {}, {}]
        baseline = evaluator.evaluate_arm(jobs, 27, calendar)
        old = coverage_check(jobs, calendar, 27)
        for key, value in old.items():
            self.assertEqual(baseline.coverage[key], value)
        first, second = sorted(jobs, key=lambda m: baseline.outcomes[m.mid]["completion_ns"])
        with patch.object(evaluator, "_coverage_margin",
                          side_effect=lambda _seed, ue, _f, _t: 0.5 if ue == first.ue else 2.0):
            impaired = evaluator.evaluate_arm(jobs, 27, calendar)
        self.assertEqual(impaired.coverage["failed_ids"], [first.mid])
        self.assertFalse(impaired.outcomes[first.mid]["timely"])
        self.assertIsNone(impaired.outcomes[first.mid]["completion_ns"])
        self.assertEqual(impaired.outcomes[first.mid]["first_radio"], "sinr")
        self.assertEqual(impaired.outcomes[second.mid]["completion_ns"],
                         baseline.outcomes[first.mid]["completion_ns"])
        self.assertEqual(impaired.costs, baseline.costs)

    def test_only_own_open_group_observations_strictly_before_freeze(self):
        jobs = [Message("p0", "periodic", 0, 0, 16_320, 4_000_000, 40),
                Message("e1", "event", 10, 0, 0, 2_000_000, 40),
                Message("e2", "event", 11, 125_000, 125_000, 2_125_000, 40)]
        calendar = [{4: "p0"}, {}, {}]
        observer = evaluator.PublicHistory(jobs, 21)
        with self.assertRaises(ValueError):
            observer.after_frame(1, {}, air.FRAME_NS + air.FREEZE_OFFSET_NS)
        with self.assertRaises(ValueError):
            observer.after_frame(0, calendar[0], air.OBSERVATION_OFFSET_NS)
        observations = [observer.after_frame(f, c, f * air.FRAME_NS + air.FREEZE_OFFSET_NS)
                        for f, c in enumerate(calendar)]
        self.assertIsNone(observations[0][1])
        self.assertEqual(observations[0][2].singleton, 1)
        result = evaluator.evaluate_arm(jobs, 21, calendar)
        self.assertEqual(result.outcomes["e1"]["reason"], "pool_closed")
        evaluator.verify_public_history(result, observations)
        with self.assertRaises(ValueError):
            evaluator.verify_public_history(result, observations[:-1])
