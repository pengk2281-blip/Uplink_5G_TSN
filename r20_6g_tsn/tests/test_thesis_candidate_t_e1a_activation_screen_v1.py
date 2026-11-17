import time
import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1 import run as R
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


class CandidateTE1AActivationScreenTests(unittest.TestCase):
    def test_bindings_and_closed_profile_count(self):
        self.assertEqual(R.validate_bindings(), R.SPEC["bindings"])
        self.assertEqual(len(T.profiles()), 225)

    def test_profile_scheduler_returns_legal_resource_conserving_action(self):
        root = S.build_root("EV_FRESH", 0)
        for quota in T.window_quotas():
            action = R.profile_action(root.observation, quota)
            self.assertIn(action, E.legal_actions(root.observation))
            self.assertLessEqual(len(action), 4)
            self.assertEqual(len({command.ue for command in action}), len(action))

    def test_exact_two_window_probability_and_terminal_values(self):
        root = S.build_root("EV_RETRY", 1)
        budget = R.Budget(time.monotonic())
        values = R.evaluate_profile(root, ((2, 1, 1), (2, 1, 1)), 1, budget)
        self.assertEqual(len(values), 5)
        self.assertTrue(all(value.denominator > 0 for value in values))
        self.assertGreater(budget.transitions, 0)

    def test_primary_key_counts_complete_messages_not_bytes(self):
        from fractions import Fraction as F
        values = (F(1, 2), F(1), F(3, 2), F(1, 4), F(4))
        self.assertEqual(R.business_key(values)[0], F(13, 4))


if __name__ == "__main__":
    unittest.main()
