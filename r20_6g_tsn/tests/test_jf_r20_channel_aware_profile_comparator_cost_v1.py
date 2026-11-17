import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_cost_v1 import (
    OllaSelector,
    load,
    run,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
AMENDMENT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_comparator_amendment_v1.json"
LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
SEPARABILITY = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_separability_v1/results.json"
RECURRENT = ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_v1.json"
INTEGRATION = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_message_integration_v1/results.json"


class ProfileComparatorCostTest(unittest.TestCase):
    def test_olla_step_ratio_targets_registered_bler(self):
        for target in (0.01, 0.10):
            selector = OllaSelector.create(target, ("periodic", "reported_event"))
            equilibrium = target * selector.nack_increment_db - (1.0 - target) * selector.ack_release_db
            self.assertAlmostEqual(equilibrium, 0.0, places=14)

    def test_nack_increases_and_ack_releases_conservative_backoff(self):
        selector = OllaSelector.create(0.10, ("periodic", "reported_event"))
        base = {"release_tick": 1, "message_id": "m", "fragment": 0, "attempt": 0, "pool": "periodic"}
        selector.update(({**base, "success": False},))
        self.assertEqual(selector.backoff_by_pool["periodic"], 1.0)
        selector.update(({**base, "release_tick": 2, "success": True},))
        self.assertAlmostEqual(selector.backoff_by_pool["periodic"], 1.0 - 1.0 / 9.0)

    def test_amendment_keeps_business_and_training_closed(self):
        amendment = load(AMENDMENT)
        self.assertTrue(all(value == 0 for value in amendment["execution_limits"].values()))
        self.assertEqual(amendment["comparators"]["public_short_belief_mpc_h2"]["horizon_epochs"], 2)
        self.assertEqual(amendment["comparators"]["public_short_belief_mpc_h2"]["belief_uniform_quantiles"], [0.25, 0.75])

    def test_target_blind_full_cost_preflight_passes(self):
        result = run(PROTOCOL, AMENDMENT, LINK, SEPARABILITY, RECURRENT, INTEGRATION, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["business_endpoint_reads"], 0)
        self.assertEqual(
            result["decision"],
            "PASS_COMPARATOR_AMENDMENT_AND_TARGET_BLIND_FULL_COST__BUSINESS_STAGE1_STILL_LOCKED",
        )


if __name__ == "__main__":
    unittest.main()
