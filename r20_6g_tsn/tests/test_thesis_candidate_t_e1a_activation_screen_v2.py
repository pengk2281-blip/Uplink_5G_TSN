import unittest

from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v2 import run as R


class CandidateTE1AActivationScreenV2Tests(unittest.TestCase):
    def test_bindings_preflight_and_limits(self):
        self.assertEqual(R.validate_bindings(), R.SPEC["bindings"])
        self.assertEqual(R.SPEC["profile_controlled_indices"], [28, 29])
        self.assertEqual(R.SPEC["common_continuation_indices"], [30, 31])
        self.assertEqual(R.SPEC["limits"]["training_updates"], 0)
        self.assertEqual(R.MAX_SECONDS, 120)


if __name__ == "__main__":
    unittest.main()
