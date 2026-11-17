import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    Request,
    action_vectors,
    load,
    pack_requests,
    run,
    validate_no_overlap,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
SEPARABILITY = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_separability_v1.json"
COMPATIBILITY = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json"
LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"


class ProfileE1CostPreflightTest(unittest.TestCase):
    def test_two_pool_action_bank_is_nine(self):
        protocol = load(PROTOCOL)
        self.assertEqual(len(action_vectors(protocol)), 9)

    def test_homogeneous_shapes_each_pack_24(self):
        protocol = load(PROTOCOL)
        requests = tuple(Request("periodic", index, index) for index in range(40))
        for profile in protocol["profile_action"]["profiles"]:
            action = (profile["id"], profile["id"])
            placements = pack_requests(requests, action, protocol)
            self.assertEqual(len(placements), 24)
            self.assertTrue(validate_no_overlap(placements, protocol))

    def test_preflight_keeps_business_and_training_closed(self):
        result = run(PROTOCOL, SEPARABILITY, COMPATIBILITY, LINK, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["channel_draws"], 0)
        self.assertEqual(result["execution"]["business_replays"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)
        self.assertEqual(result["decision"], "PASS_TWO_POOL_PROFILE_ACTION_AND_COMPONENT_COST__BLOCK_CHANNEL_KERNEL_AND_INTEGRATED_E1_COST")


if __name__ == "__main__":
    unittest.main()
