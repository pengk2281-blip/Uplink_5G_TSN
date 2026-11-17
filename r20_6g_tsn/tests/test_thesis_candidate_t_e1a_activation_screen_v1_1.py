import unittest
from fractions import Fraction as F

from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1_1 import run as R
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T


class CandidateTE1AFormalSuccessorTests(unittest.TestCase):
    def test_bindings_and_frozen_limits(self):
        self.assertEqual(R.validate_bindings(), R.SPEC["bindings"])
        self.assertEqual(R.MAX_SECONDS, 120)
        self.assertEqual(R.MAX_TRANSITIONS, 250000)
        self.assertEqual(R.SPEC["limits"]["training_updates"], 0)

    def test_selection_detects_zero_primary_gap(self):
        profiles = T.profiles()
        p0, p1 = profiles[0], profiles[-1]
        neutral = (F(1), F(1), F(1), F(1), F(4))
        trade = (F(2), F(0), F(1), F(1), F(4))
        tables = {
            "r0": {profile: (trade if profile == p1 else neutral) for profile in profiles},
            "r1": {profile: neutral for profile in profiles},
        }
        selected = R.select_results(tables)
        self.assertEqual(selected["primary_gap"], 0)
        self.assertEqual(selected["decision"], "STOP_NO_ROOTWISE_PRIMARY_ADAPTATION_GAP")

    def test_selection_detects_strict_rootwise_gap(self):
        profiles = T.profiles()
        p0, p1 = profiles[0], profiles[-1]
        base = (F(0), F(0), F(0), F(0), F(1))
        tables = {
            "r0": {profile: ((F(1), F(0), F(0), F(0), F(1))
                              if profile == p0 else base) for profile in profiles},
            "r1": {profile: ((F(0), F(1), F(0), F(0), F(1))
                              if profile == p1 else base) for profile in profiles},
        }
        selected = R.select_results(tables)
        self.assertGreater(selected["primary_gap"], 0)
        self.assertEqual(selected["decision"], "PASS_E1A_STRUCTURAL_GAP_ONLY")


if __name__ == "__main__":
    unittest.main()
