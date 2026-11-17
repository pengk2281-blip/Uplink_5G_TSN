import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_bound_logic_v1_2 as B


class JfR20VqStageABoundLogicV12Tests(unittest.TestCase):
    def test_actionwise_optimism_does_not_order_adaptation_gap(self):
        probabilities = (0.5, 0.5)
        lower = ((1.0, 0.6), (0.0, 1.0))
        upper = ((1.0, 0.6), (1.0, 1.0))
        self.assertTrue(all(l <= u for lr, ur in zip(lower, upper) for l, u in zip(lr, ur)))
        self.assertAlmostEqual(B.adaptation_gap(lower, probabilities), 0.2)
        self.assertAlmostEqual(B.adaptation_gap(upper, probabilities), 0.0)

    def test_cross_envelope_is_a_valid_gap_upper(self):
        probabilities = (0.5, 0.5)
        lower = ((1.0, 0.6), (0.0, 1.0))
        upper = ((1.0, 0.6), (1.0, 1.0))
        bound = B.valid_cross_envelope_gap_upper(lower, upper, probabilities)
        self.assertAlmostEqual(bound, 0.2)
        self.assertGreaterEqual(bound, B.adaptation_gap(lower, probabilities))

    def test_exact_singleton_distribution(self):
        distribution = B.singleton_distribution(2, 2)
        self.assertEqual(len(distribution), 3)
        self.assertAlmostEqual(distribution[0], 0.5)
        self.assertAlmostEqual(distribution[1], 0.0)
        self.assertAlmostEqual(distribution[2], 0.5)

    def test_mean_plugin_fails_under_capacity_truncation(self):
        distribution = B.singleton_distribution(2, 2)
        mean = sum(index * probability for index, probability in enumerate(distribution))
        self.assertAlmostEqual(mean, 1.0)
        self.assertAlmostEqual(B.expected_truncated_singletons(2, 2, 1), 0.5)
        self.assertNotEqual(min(mean, 1), B.expected_truncated_singletons(2, 2, 1))

    def test_audit_does_not_evaluate_project_methods(self):
        result = B.audit_summary()
        self.assertEqual(result["status"], "PASS_BOUND_LOGIC_CORRECTION__FULL_STAGE_A_NOT_EXECUTED")
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)
        self.assertEqual(result["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
