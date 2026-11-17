import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_preflight_v1_1 as P


class JfR20VqStageAPreflightV11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = P.load_contract()

    def test_contract_closes_without_learning(self):
        checks = P.validate_contract(self.contract)
        self.assertIn("time_frequency_units_and_signatures_are_separate", checks)
        self.assertIn("stage_a_has_no_learning_or_optimizer", checks)

    def test_cb_costs_ignore_signature_multiplicity(self):
        costs = P.cb_cost_classes(self.contract)
        shapes = P.cb_shape_classes(self.contract)
        self.assertTrue(costs)
        self.assertGreater(len(shapes), len(costs))
        self.assertEqual(costs[0], 1)
        self.assertLessEqual(costs[-1], 192)
        self.assertEqual(
            self.contract["resource_adapter"]["choice_separation"]["resource_cost"],
            "g*c_cb, not q*c_cb",
        )

    def test_payload_classes_follow_complete_tb_demand(self):
        classes = P.payload_classes(2, 31, 2)
        self.assertEqual(classes, ((1, 1, 31), (2, 32, 62), (3, 63, 93), (4, 94, 124)))

    def test_strict_cqf_boundary(self):
        self.assertEqual(P.strict_next_boundary(3839, 0, 3840), 3840)
        self.assertEqual(P.strict_next_boundary(3840, 0, 3840), 7680)

    def test_phase_equivalence_is_finite_and_compressed(self):
        for deadline in (1, 2, 5):
            count = P.cqf_phase_equivalence_count(self.contract, deadline)
            self.assertGreaterEqual(count, 1)
            self.assertLess(count, self.contract["tsn_adapter"]["cycle_ticks"])

    def test_summary_requires_factorized_representation(self):
        summary = P.structural_summary(self.contract)
        self.assertEqual(summary["status"], "PASS_TARGET_BLIND_STRUCTURE_PREFLIGHT")
        self.assertGreater(summary["scalar_cost_collapsed_cartesian_cells"], 0)
        self.assertGreater(
            summary["cb_shape_cartesian_upper_cells"],
            summary["scalar_cost_collapsed_cartesian_cells"],
        )
        self.assertEqual(summary["business_objectives_evaluated"], 0)
        self.assertEqual(summary["controllers_evaluated"], 0)
        self.assertEqual(summary["training_updates"], 0)
        self.assertEqual(summary["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
