import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_certified_tail_v1_4 as C


class JfR20VqStageACertifiedTailV14Tests(unittest.TestCase):
    def setUp(self):
        self.contract = C.load_contract()

    def test_contract_validation(self):
        checks = C.validate_contract(self.contract)
        self.assertEqual(len(checks), 6)
        self.assertIn("tail_retained_as_certified_interval_not_silent_truncation", checks)

    def test_registered_worst_case_bound(self):
        bounds = C.certified_bounds(50, 99, 1000)
        self.assertAlmostEqual(bounds["single_period_tail_probability"], 3.20006532458515e-10)
        self.assertAlmostEqual(
            bounds["arrival_weighted_two_policy_gap_error_upper_bound"],
            6.406651926578891e-7,
        )
        self.assertLess(bounds["arrival_weighted_two_policy_gap_error_upper_bound"], 0.001)

    def test_lambda_50_is_worst_registered_branch(self):
        heavy = C.certified_bounds(50, 99, 1000)
        light = C.certified_bounds(10, 99, 1000)
        self.assertLessEqual(
            light["arrival_weighted_two_policy_gap_error_upper_bound"],
            heavy["arrival_weighted_two_policy_gap_error_upper_bound"],
        )

    def test_no_business_or_learning_execution(self):
        result = C.summary(self.contract)
        self.assertFalse(result["formal_stage_a_executed"])
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
