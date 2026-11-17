from __future__ import annotations

import unittest

from r20_6g_tsn.research import jf_r20_adaptive_rl_value_admission_v1 as M


class AdaptiveRlValueAdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = M.diagnose()

    def test_current_fixture_has_zero_mixture_adaptive_gap(self) -> None:
        current = self.result["current_fixture"]
        self.assertTrue(current["common_optimal_action_exists"])
        self.assertTrue(current["adaptive_gap_exactly_zero_for_every_mixture_over_registered_roots"])

    def test_current_fixture_does_not_activate_periodic_vq(self) -> None:
        current = self.result["current_fixture"]
        self.assertTrue(current["all_legal_actions_periodic_protected"])
        self.assertFalse(current["periodic_vq_action_value_identifiable"])

    def test_successor_uses_only_registered_mechanisms(self) -> None:
        successor = self.result["source_supported_successor"]
        self.assertEqual(successor["retry_eligible_deadline_periods"], [2, 5])
        self.assertTrue(all(successor["source_checks"].values()))
        self.assertFalse(successor["fresh_stationary_poisson_history_predictable"])
        self.assertFalse(successor["beta_phase_is_adaptive_information"])

    def test_no_training_or_new_business_access(self) -> None:
        controls = self.result["controls"]
        self.assertEqual(controls["traffic_samples"], 0)
        self.assertEqual(controls["training_updates"], 0)
        self.assertEqual(controls["evaluation_or_confirmation_accesses"], 0)
        self.assertFalse(controls["parameter_scan"])


if __name__ == "__main__":
    unittest.main()
