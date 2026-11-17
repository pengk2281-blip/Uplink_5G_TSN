import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_factorized_v1_1 as F


class JfR20VqStageAFactorizedV11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = F.load_contract()

    def test_exact_symbol_mapping_recovers_retained_windows(self):
        self.assertEqual(F.data_window_symbol_ranges(self.contract), ((7, 9), (19, 21)))
        intervals = F.symbol_intervals(self.contract)
        self.assertEqual(intervals[7].start_tick, 7688)
        self.assertEqual(intervals[20].end_tick, 23048)

    def test_equal_scalar_cost_is_not_packing_equivalence(self):
        narrow_long = F.packing_outcome(self.contract, 1, 2, 12, 0, 7)
        wide_short = F.packing_outcome(self.contract, 2, 1, 12, 0, 7)
        self.assertEqual(narrow_long.scalar_cost, wide_short.scalar_cost)
        self.assertEqual(narrow_long.data_lanes_after_cb, (3, 4))
        self.assertEqual(wide_short.data_lanes_after_cb, (2, 4))

    def test_time_placement_changes_service_even_at_same_cost(self):
        overlaps = F.packing_outcome(self.contract, 1, 2, 12, 0, 7)
        avoids = F.packing_outcome(self.contract, 1, 2, 12, 0, 0)
        self.assertEqual(overlaps.scalar_cost, avoids.scalar_cost)
        self.assertNotEqual(overlaps.data_lanes_after_cb, avoids.data_lanes_after_cb)
        self.assertEqual(avoids.data_lanes_after_cb, (4, 4))

    def test_signature_multiplicity_does_not_enter_packing(self):
        outcome = F.packing_outcome(self.contract, 1, 2, 12, 0, 7)
        self.assertFalse(hasattr(outcome, "s"))
        self.assertEqual(outcome.scalar_cost, 24)
        self.assertAlmostEqual(F.expected_shared_singletons(1, 12), 1.0)
        self.assertAlmostEqual(F.expected_shared_singletons(2, 1), 0.0)
        self.assertGreater(F.optimistic_collision_free_detections(2), 0.0)

    def test_response_causality_skips_started_window(self):
        cb = F.packing_outcome(self.contract, 1, 2, 12, 0, 7)
        self.assertEqual(cb.cb_end_tick, 9880)
        self.assertEqual(F.earliest_eligible_window(self.contract, cb.cb_end_tick, 0, 2), 1)
        self.assertEqual(
            F.earliest_eligible_window(self.contract, cb.cb_end_tick, 12000, 2),
            2,
        )

    def test_message_and_cqf_complete_only_after_all_fragments(self):
        entry_one = F.complete_message_gateway_entry(self.contract, 0, 1, 2)
        entry_two = F.complete_message_gateway_entry(self.contract, 0, 2, 2)
        self.assertIsNotNone(entry_one)
        self.assertIsNotNone(entry_two)
        self.assertGreater(entry_two, entry_one)
        completion = F.cqf_endpoint_completion(self.contract, entry_two, 0, 2)
        self.assertGreater(completion, entry_two)
        self.assertIsNone(F.complete_message_gateway_entry(self.contract, 3, 2, 2))

    def test_summary_compresses_without_evaluating_a_controller(self):
        summary = F.structural_summary(self.contract)
        self.assertEqual(summary["status"], "PASS_FACTORIZED_STRUCTURAL_CORE")
        self.assertGreater(summary["packing"]["compression_ratio"], 1.0)
        self.assertEqual(summary["packing"]["g_aware_packing_effect_classes"], 10380)
        self.assertEqual(summary["packing"]["nondominated_g_aware_packing_classes"], 2062)
        self.assertGreater(summary["packing"]["nondominated_compression_ratio"], 5.0)
        self.assertTrue(summary["geometry_counterexample"]["different_data_service"])
        self.assertEqual(summary["business_objectives_evaluated"], 0)
        self.assertEqual(summary["controllers_evaluated"], 0)
        self.assertEqual(summary["training_updates"], 0)
        self.assertEqual(summary["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
