import math
import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_srs_estimation_envelope_v1 import (
    estimation_parameters,
    run,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_srs_estimation_envelope_v1.json"
LINK_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"


class SrsEstimationEnvelopeTest(unittest.TestCase):
    def test_source_error_formula_at_zero_db(self):
        sigma2, gamma = estimation_parameters(0.0, 9.0)
        self.assertAlmostEqual(sigma2, 1.0 / (10.0 ** 0.9), places=14)
        self.assertAlmostEqual(gamma, math.sqrt(1.0 / (1.0 + sigma2)), places=14)

    def test_estimator_quality_increases_with_sinr(self):
        low_sigma2, low_gamma = estimation_parameters(-5.0, 9.0)
        high_sigma2, high_gamma = estimation_parameters(10.0, 9.0)
        self.assertGreater(low_sigma2, high_sigma2)
        self.assertLess(low_gamma, high_gamma)

    def test_primary_age_is_shorter_than_source_baseline(self):
        result = run(CONFIG, LINK_CONFIG, None)
        primary = result["primary_edge_rows"][0]
        baseline = result["source_baseline_edge_rows"][0]
        self.assertEqual(primary["application_age_interval_ms"], [1.0, 2.0])
        self.assertEqual(baseline["application_age_interval_ms"], [4.0, 9.0])

    def test_contract_is_target_blind(self):
        result = run(CONFIG, LINK_CONFIG, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["random_channel_draws"], 0)
        self.assertEqual(result["execution"]["business_replays"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
