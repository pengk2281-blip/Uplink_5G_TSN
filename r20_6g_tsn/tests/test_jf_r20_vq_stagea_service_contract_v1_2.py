import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as S


class JfR20VqStageAServiceContractV12Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = S.load_contract()

    def test_contract_validation(self):
        checks = S.validate_contract(self.contract)
        self.assertIn("shared_resource_ledger_closes", checks)
        self.assertIn("no_business_execution_or_learning_authorized", checks)

    def test_beta_grid_is_a_probability_distribution(self):
        probabilities = S.beta_subframe_probabilities()
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertEqual(max(range(1000), key=probabilities.__getitem__), 400)

    def test_periodic_pattern_is_inherited_exactly(self):
        self.assertEqual(
            S.periodic_arrivals_by_ms(self.contract),
            (("A0", "B0"), ("A1",), ("A0", "B1"), ("A1",)),
        )

    def test_cb_resource_is_not_free_outside_data_symbols(self):
        self.assertFalse(S.resource_feasible(self.contract, 24, ((4, 0, 0), (4, 0, 0))))
        self.assertTrue(S.resource_feasible(self.contract, 24, ((3, 0, 0), (4, 0, 0))))

    def test_cqf_uses_both_frame_and_bit_caps(self):
        self.assertEqual(S.cqf_frames_per_cycle(self.contract, 20), 3)
        self.assertEqual(S.cqf_frames_per_cycle(self.contract, 500), 2)

    def test_summary_is_not_a_business_result(self):
        result = S.summary(self.contract)
        self.assertFalse(result["formal_stage_a_executed"])
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)
        self.assertEqual(result["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
