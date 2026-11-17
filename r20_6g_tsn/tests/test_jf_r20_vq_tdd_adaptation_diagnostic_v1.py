import unittest

from r20_6g_tsn.research import jf_r20_vq_tdd_adaptation_diagnostic_v1 as D


class JfR20VqTddAdaptationDiagnosticV1Tests(unittest.TestCase):
    def test_source_dddsu_is_not_phase_blind_one_ms_service(self):
        result = D.diagnostic_summary()
        self.assertEqual(
            result["source_dddsu"]["uplink_symbols_by_aligned_1ms_period"],
            [0, 2, 14, 0, 16],
        )
        self.assertGreater(result["source_dddsu"]["maximum_no_uplink_ms"], 1.0)
        self.assertEqual(
            result["source_dddsu"]["direct_reuse_decision"],
            "reject_as_primary_mixed_flow_pattern",
        )

    def test_adapted_su_has_uplink_each_ms_and_expected_upper_bound(self):
        result = D.diagnostic_summary()
        self.assertEqual(result["adapted_su"]["uplink_symbols_per_ms"], 16)
        self.assertEqual(result["adapted_su"]["necessary_radio_tb_upper_per_ms"], 31)
        self.assertLess(result["adapted_su"]["maximum_no_uplink_ms"], 0.5)

    def test_adaptation_remains_qualified_and_no_e1_was_run(self):
        result = D.diagnostic_summary()
        self.assertEqual(
            result["status"],
            "SOURCE_DDDSU_NOT_DIRECTLY_ADMISSIBLE__SU_RESEARCH_ADAPTATION_CONDITIONALLY_READY",
        )
        self.assertFalse(result["decision"]["formal_e1_execution_authorized"])
        for field in (
            "traffic_samples",
            "business_objectives_evaluated",
            "controllers_evaluated",
            "optimizer_constructions",
            "training_updates",
            "confirmation_accesses",
        ):
            self.assertEqual(result[field], 0)


if __name__ == "__main__":
    unittest.main()
