import unittest

from r20_6g_tsn.research import jf_r20_vq_30khz_cqf_alignment_audit_v1 as A


class JfR20Vq30KhzCqfAlignmentAuditV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = A._load_json(A.DEFAULT_AUDIT_CONTRACT)
        cls.adapter = A.load_adapter_contract()
        cls.service = A.load_service_contract()
        cls.study = A._load_json(A.DEFAULT_STUDY_PROFILE)
        cls.result = A.audit_summary(cls.audit, cls.adapter, cls.service, cls.study)

    def test_30khz_slot_and_cqf_share_an_exact_grid(self):
        profile = self.result["primary_profile"]
        self.assertEqual(profile["cqf_cycles_per_slot"], 4)
        self.assertTrue(profile["slot_boundaries_coincide_with_cqf"])
        self.assertFalse(profile["periods_equal"])

    def test_radio_gateway_entries_have_two_exact_residues(self):
        phase = self.result["radio_to_cqf_phase"]
        self.assertEqual(phase["data_window_end_residues"], (2200, 8))
        self.assertEqual(phase["gateway_entry_ticks"], (12512, 25680))
        self.assertEqual(phase["gateway_entry_residues"], (992, 2640))

    def test_all_deadlines_have_three_phase_equivalence_classes(self):
        self.assertEqual(
            self.result["radio_to_cqf_phase"]["phase_class_counts"],
            {"1": 3, "2": 3, "5": 3},
        )
        one_ms = self.result["radio_to_cqf_phase"]["deadline_phase_classes"]["1"]
        self.assertEqual(sum(item["phase_count"] for item in one_ms), 3840)

    def test_sixty_khz_is_not_a_one_field_change(self):
        switch = self.result["sixty_khz_not_a_scalar_substitution"]
        self.assertEqual(switch["current_data_symbols_per_tb"], 2)
        self.assertEqual(switch["joint_flow_alignment_symbols"], 7)
        self.assertTrue(all(value for key, value in switch.items() if key.startswith("requires_")))

    def test_formal_parser_is_blocked_before_business_values(self):
        readiness = self.result["formal_stage_a_readiness"]
        self.assertFalse(readiness["ready"])
        self.assertEqual(
            readiness["missing_cross_period_semantics"],
            (
                "cross_period_action_application",
                "overlapping_arrival_queue_state",
                "failed_access_retry_schedule",
                "static_periodic_phase_policy",
            ),
        )
        self.assertEqual(self.result["business_objectives_evaluated"], 0)
        self.assertFalse(self.result["formal_stage_a_executed"])


if __name__ == "__main__":
    unittest.main()
