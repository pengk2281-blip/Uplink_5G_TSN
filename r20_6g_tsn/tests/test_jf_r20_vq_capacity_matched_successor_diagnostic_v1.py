import unittest

from r20_6g_tsn.research import jf_r20_vq_capacity_matched_successor_diagnostic_v1 as D


class JfR20VqCapacityMatchedSuccessorDiagnosticV1Tests(unittest.TestCase):
    def test_radio_capacity_envelope_reproduces_old_slice_and_full_bound(self):
        contract = D.load_contract()
        self.assertEqual(D.radio_tb_upper(4, contract), 7)
        self.assertEqual(D.radio_tb_upper(7, contract), 12)
        self.assertEqual(D.radio_tb_upper(28, contract), 55)

    def test_light_one_tb_cell_has_only_a_necessary_feasible_region(self):
        result = D.diagnostic_summary()
        self.assertEqual(
            result["key_findings"]["light_one_tb_sensitivity_minimum_uplink_symbols_radio_only"],
            7,
        )
        self.assertTrue(
            result["key_findings"][
                "light_one_tb_sensitivity_joint_necessary_feasible"
            ]
        )

    def test_heavy_equal_sla_is_blocked_by_current_common_cqf_path(self):
        result = D.diagnostic_summary()
        self.assertEqual(
            result["key_findings"]["heavy_one_tb_sensitivity_minimum_uplink_symbols_radio_only"],
            27,
        )
        self.assertFalse(
            result["key_findings"][
                "heavy_one_tb_sensitivity_common_path_cqf_feasible"
            ]
        )
        self.assertAlmostEqual(
            result["key_findings"][
                "heavy_one_tb_max_event_timely_fraction_current_common_path"
            ],
            0.45242,
        )

    def test_no_controller_or_training_was_executed(self):
        result = D.diagnostic_summary()
        self.assertIsNone(result["key_findings"]["absolute_vq_service_targets"])
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["traffic_samples"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
