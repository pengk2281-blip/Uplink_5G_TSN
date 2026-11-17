import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_cross_period_contract_v1_3 as C


class JfR20VqStageACrossPeriodContractV13Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = C.load_contract()

    def test_contract_validation(self):
        checks = C.validate_contract(self.contract)
        self.assertEqual(len(checks), 8)
        self.assertIn("per_period_action_and_cross_period_state_close", checks)
        self.assertIn("only_target_blind_kernel_preflight_authorized", checks)

    def test_arrival_horizon_has_a_complete_drain(self):
        horizon = self.contract["time_and_horizon"]
        self.assertEqual(horizon["arrival_periods"], 1000)
        self.assertEqual(horizon["total_evaluation_periods"], 1005)
        self.assertGreaterEqual(
            horizon["drain_periods"], horizon["maximum_event_deadline_periods"]
        )

    def test_static_removes_public_periodic_phase_advantage(self):
        static = self.contract["comparison_policies"]["optimized_static"]
        self.assertIn("four-entry action calendar", static["form"])
        self.assertIn("deterministic phase", static["information"])
        self.assertIn("current realized active count", static["forbidden"])

    def test_oracle_does_not_see_the_future(self):
        oracle = self.contract["comparison_policies"]["state_oracle"]
        self.assertIn("current period's realized new event-active count", oracle["extra_information"])
        self.assertIn("future arrivals", oracle["forbidden"])
        self.assertIn("future occupancy", oracle["forbidden"])

    def test_access_retry_is_not_confused_with_data_retry(self):
        access = self.contract["event_access_queue"]
        self.assertIn("deadline feasibility only", access["access_attempt_limit"])
        self.assertIn("two-attempt limit applies to data TBs", access["access_attempt_limit"])

    def test_preflight_cannot_silently_change_evaluator(self):
        exact = self.contract["exactness_and_budget"]
        self.assertFalse(exact["monte_carlo_fallback"])
        self.assertEqual(exact["if_not_finite_or_not_within_budget"], "E1A_INCOMPLETE_BUDGET")
        self.assertIn("change SCS", exact["forbidden_budget_response"])

    def test_summary_contains_no_business_result(self):
        result = C.summary(self.contract)
        self.assertTrue(result["target_blind_kernel_preflight_authorized"])
        self.assertFalse(result["formal_stage_a_executed"])
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
