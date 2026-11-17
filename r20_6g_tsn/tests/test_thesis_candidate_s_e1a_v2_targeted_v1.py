import copy
import time
import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as V1
from r20_6g_tsn.research.thesis_candidate_s_e1a_v2_targeted_v1 import run as T
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


class CandidateSV2TargetedTests(unittest.TestCase):
    def test_business_key_follows_frozen_order(self):
        a = (V1.F(1), V1.F(0), V1.F(0), V1.F(0), V1.F(4))
        b = (V1.F(0), V1.F(1), V1.F(2), V1.F(1), V1.F(1))
        self.assertGreater(T.business_key(a), T.business_key(b))
        c = (V1.F(1), V1.F(0), V1.F(0), V1.F(1), V1.F(4))
        self.assertGreater(T.business_key(c), T.business_key(a))

    def test_trusted_step_matches_v1_on_root_branches(self):
        root = V1.build_root("EV_FRESH", 0)
        dummy = V1.RunBudget(time.monotonic())
        checked = 0
        for action in E.legal_actions(root.observation):
            for outcomes, _ in V1.outcome_rows(action):
                expected = V1.branch(root, action, outcomes, dummy)
                actual = copy.deepcopy(root)
                T.trusted_force_step(actual, action, outcomes)
                self.assertEqual(expected.observation, actual.observation)
                self.assertEqual(V1.hidden_fingerprint(expected), V1.hidden_fingerprint(actual))
                self.assertEqual(expected.attempts, actual.attempts)
                self.assertEqual(expected.commands, actual.commands)
                checked += 1
        self.assertEqual(checked, 211)


if __name__ == "__main__":
    unittest.main()
