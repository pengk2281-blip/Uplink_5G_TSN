import unittest

from r20_6g_tsn.research import jf_r20_vq_capacity_contract_observation_diagnostic_v1 as D


class JfR20VqCapacityContractObservationDiagnosticV1Tests(unittest.TestCase):
    def test_registered_capacity_and_periodic_counts(self):
        result = D.diagnostic_summary()
        self.assertEqual(result["capacity"]["necessary_tb_cap_per_period"], 7)
        self.assertEqual(result["capacity"]["total_tb_upper_bound"], 7035)
        self.assertEqual(result["mixed_flow_demand"]["periodic_messages"], 1500)
        self.assertEqual(
            result["mixed_flow_demand"]["periodic_messages_by_flow"],
            {"A0": 500, "A1": 500, "B0": 250, "B1": 250},
        )

    def test_relative_protection_is_not_misread_as_absolute_sla(self):
        result = D.diagnostic_summary()
        self.assertIsNone(result["contract"]["absolute_timely_rate_target"])
        self.assertEqual(
            result["contract"]["absolute_contract_feasibility"],
            "not_evaluable_until_rho_is_registered",
        )
        self.assertAlmostEqual(
            result["contract"]["all_periodic_plus_one_tb_light_event_upper"],
            0.5535,
        )
        self.assertEqual(
            result["status"],
            "CAPACITY_ENVELOPE_CLOSED__ABSOLUTE_VQ_TARGETS_UNREGISTERED",
        )

    def test_observation_boundary_blocks_true_arrival_vq(self):
        result = D.diagnostic_summary()
        self.assertEqual(result["observation"]["online_true_unreported_arrivals"], "unavailable")
        self.assertFalse(result["decision"]["formal_controller_probe_authorized"])
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["traffic_samples"], 0)
        self.assertEqual(result["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
