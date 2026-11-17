import unittest

from r20_6g_tsn.research.jf_r20_channel_aware_formal_runner_contract_audit_v1 import run


class ChannelAwareFormalRunnerContractAuditTest(unittest.TestCase):
    def test_formal_runner_is_blocked_before_business_access(self):
        result = run(output_path=None)
        self.assertEqual(
            result["decision"],
            "BLOCK_LOCKED_FORMAL_RUNNER_PREFLIGHT__SRS_POPULATION_AND_ELIGIBILITY_CONTRACT_REQUIRED",
        )
        self.assertFalse(result["checks"]["all_formal_srs_population_fields_are_closed"])
        self.assertTrue(all(value == 0 for value in result["execution"].values()))

    def test_recoverable_access_coordinates_are_not_mistaken_for_srs_closure(self):
        result = run(output_path=None)
        self.assertEqual(result["recoverable_parent_bindings"]["cb_window_ticks"], [13168, 15360])
        self.assertEqual(result["recoverable_parent_bindings"]["response_delay_ticks"], 2209)
        self.assertIn("users_or_orthogonal_resources_per_srs_occasion", result["missing_contract_fields"])

    def test_technical_population_is_not_formal_capacity(self):
        result = run(output_path=None)
        self.assertEqual(result["technical_fixture_boundary"]["ue_population_per_pool"], 64)
        self.assertTrue(result["technical_fixture_boundary"]["cannot_be_promoted_to_formal_srs_capacity"])


if __name__ == "__main__":
    unittest.main()
