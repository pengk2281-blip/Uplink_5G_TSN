import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    _applied_actions,
    load,
    profile_adapter,
    run,
    run_trace,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
INTEGRATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_message_integration_preflight_v1.json"
LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"


class ProfileMessageIntegrationTest(unittest.TestCase):
    def test_adapter_preserves_one_32_byte_pdu_per_tb(self):
        self.assertEqual(profile_adapter()["resource_adapter"]["data_unit"]["useful_fragment_bytes"], 32)

    def test_action_has_exactly_one_epoch_lead(self):
        config = load(INTEGRATION)
        applied = _applied_actions(config, 6)
        decisions = tuple(tuple(item) for item in config["technical_fixture"]["decision_action_cycle"])
        self.assertEqual(applied[0], tuple(config["technical_fixture"]["bootstrap_action"]))
        self.assertEqual(applied[1:6], decisions[:5])

    def test_minimal_integrated_trace_exercises_ack_retry_and_cqf(self):
        trace = run_trace(load(PROTOCOL), load(INTEGRATION), load(LINK), load(SEPARABILITY), 12)
        self.assertTrue(all(trace["checks"].values()))
        self.assertGreater(trace["retries"], 0)
        self.assertGreater(trace["cqf_service_records"], 0)

    def test_preflight_stops_before_undefined_comparator_cost(self):
        result = run(PROTOCOL, INTEGRATION, LINK, SEPARABILITY, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["business_endpoint_reads"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)
        self.assertEqual(
            result["decision"],
            "PASS_MINIMAL_PROFILE_MESSAGE_ACK_CQF_INTEGRATION__BLOCK_UNDERSPECIFIED_COMPARATORS_AND_FULL_COST_GATE",
        )


if __name__ == "__main__":
    unittest.main()
