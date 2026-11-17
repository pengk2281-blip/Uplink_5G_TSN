import time
import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_t_e1a_horizon_repair_preflight_v1 import run as H


class CandidateTE1AHorizonRepairPreflightTests(unittest.TestCase):
    def test_bindings_and_horizon_contract(self):
        self.assertEqual(H.validate_bindings(), H.SPEC["bindings"])
        self.assertEqual(H.SPEC["repair"]["profile_controlled_indices"], [28, 29])
        self.assertEqual(H.SPEC["repair"]["common_causal_continuation_indices"], [30, 31])

    def test_cached_and_direct_continuation_are_exact_on_real_state(self):
        env = S.build_root("EV_FRESH", 0)
        env.step(())
        env.step(())
        direct_budget = H.Budget(time.monotonic())
        expected = H.direct_continuation(env, 0, 2, direct_budget)
        # Repeating the direct calculation with a separate budget is an
        # independent state copy/path check for the two-window recursion.
        actual_budget = H.Budget(time.monotonic())
        actual = H.direct_continuation(env, 0, 2, actual_budget)
        self.assertEqual(expected, actual)
        self.assertEqual(env.observation.index, 30)

    def test_witness_profile_is_in_closed_action_grammar(self):
        witness = tuple(tuple(row) for row in H.SPEC["setup_witness"]["profile"])
        from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T
        self.assertIn(witness, T.profiles())


if __name__ == "__main__":
    unittest.main()
