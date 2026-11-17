import unittest
from fractions import Fraction as F

from r20_6g_tsn.research.thesis_candidate_u_e1a_cost_preflight_v1 import run as R


class CandidateUE1ACostPreflightTests(unittest.TestCase):
    def test_bindings_and_permissions(self):
        self.assertEqual(R.SPEC["bindings"], R.validate_bindings())
        self.assertEqual(0, R.SPEC["hard_budget"]["training_updates"])
        self.assertNotIn("best or worst profile", R.SPEC["outputs_allowed"])

    def test_decision_root_and_lead_mass(self):
        root = R.build_root26()
        budget = R.Budget(R.time.monotonic())
        states = R.expand_lead(root, budget)
        self.assertEqual(F(1), sum(mass for _, mass in states.values()))
        self.assertTrue(states)
        self.assertTrue(all(env.observation.index == 28 for env, _ in states.values()))

    def test_profile_grammar_and_budget_formula(self):
        self.assertEqual(25, len(R.profiles()))
        self.assertEqual({"wall_seconds": 90, "exact_transitions": 10000,
                          "derivation": "representative root measured cost times 8, rounded upward"},
                         R.rounded_caps(10.1, 1234))


if __name__ == "__main__":
    unittest.main()
