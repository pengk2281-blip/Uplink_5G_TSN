import unittest

from r20_6g_tsn.research.jf_r20_channel_aware_srs_population_contract_v1 import run


class ChannelAwareSrsPopulationContractTest(unittest.TestCase):
    def test_source_qualified_finite_contract_passes_without_business_access(self):
        result = run(output_path=None)
        self.assertEqual(
            result["decision"],
            "PASS_SOURCE_QUALIFIED_FINITE_SRS_POPULATION_CONTRACT__AUTHORIZE_LOCKED_TECHNICAL_RUNNER_PREFLIGHT_ONLY",
        )
        self.assertTrue(all(result["checks"].values()))
        self.assertTrue(all(value == 0 for value in result["execution"].values()))

    def test_one_occasion_is_partitioned_into_four_periodic_and_eight_event_entities(self):
        summary = run(output_path=None)["resource_summary"]
        self.assertEqual(summary["maximum_entities_per_occasion"], 12)
        self.assertEqual(summary["periodic_reserved"], 4)
        self.assertEqual(summary["reported_event_budget"], 8)
        self.assertEqual(summary["unreported_event_budget"], 0)

    def test_new_report_cannot_receive_same_epoch_srs(self):
        result = run(output_path=None)
        self.assertTrue(result["checks"]["new_report_misses_same_epoch_srs"])
        self.assertFalse(result["resource_summary"]["same_epoch_new_report_srs"])


if __name__ == "__main__":
    unittest.main()
