import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import (
    KeyedChannelSrsKernel,
    load,
    run,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
PREFLIGHT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_channel_srs_kernel_preflight_v1.json"
LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"


class ChannelSrsKernelTest(unittest.TestCase):
    def kernel(self):
        return KeyedChannelSrsKernel(load(PROTOCOL), load(LINK), "UNIT_TEST_CHANNEL_SRS", 0)

    def test_keyed_path_is_call_order_invariant_and_future_isolated(self):
        first = self.kernel()
        expected = first.public_observation("ue-7", 8)
        first.diagnostic_srs("ue-7", 80)
        self.assertEqual(expected, first.public_observation("ue-7", 8))

        second = self.kernel()
        second.public_observation("unrelated", 20)
        self.assertEqual(expected, second.public_observation("ue-7", 8))

    def test_public_view_has_one_epoch_lead_and_no_true_channel(self):
        observation = self.kernel().public_observation("ue-1", 3)
        self.assertEqual(observation.measurement_epoch, 3)
        self.assertEqual(observation.decision_epoch, 3)
        self.assertEqual(observation.application_epoch, 4)
        self.assertEqual(observation.age_at_application_ms, 1.0)
        self.assertFalse(hasattr(observation, "true_application_channel"))
        self.assertFalse(hasattr(observation, "future_channel"))

    def test_ue_static_terms_are_fixed_across_epochs(self):
        kernel = self.kernel()
        before = kernel.ue_static("ue-2")
        kernel.diagnostic_srs("ue-2", 50)
        self.assertEqual(before, kernel.ue_static("ue-2"))
        self.assertGreaterEqual(before.distance_2d_m, 1.0)

    def test_formal_technical_preflight_passes_without_business_access(self):
        result = run(PROTOCOL, PREFLIGHT, LINK, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["business_replays"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)
        self.assertEqual(
            result["decision"],
            "PASS_KEYED_CORRELATED_CHANNEL_AND_CAUSAL_SRS_KERNEL__BLOCK_INTEGRATED_MESSAGE_ACK_CQF_COST",
        )


if __name__ == "__main__":
    unittest.main()
