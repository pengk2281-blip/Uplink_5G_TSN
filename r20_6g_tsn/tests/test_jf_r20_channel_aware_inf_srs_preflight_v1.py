import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_inf_srs_preflight_v1 import (
    bessel_j0,
    correlation,
    run,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_inf_srs_contract_v1.json"


class InfSrsPreflightTest(unittest.TestCase):
    def test_j0_reference_values(self):
        self.assertAlmostEqual(bessel_j0(0.0), 1.0, places=15)
        self.assertAlmostEqual(bessel_j0(1.0), 0.7651976865579666, places=14)
        self.assertAlmostEqual(bessel_j0(2.0), 0.22389077914123567, places=14)

    def test_static_channel_has_unit_aging_correlation(self):
        self.assertEqual(correlation(0.0, 4.0, 3.0), 1.0)

    def test_age_reduces_primary_low_mobility_correlation(self):
        self.assertGreater(correlation(3.0, 4.0, 1.0), correlation(3.0, 4.0, 3.0))

    def test_contract_is_causal_and_business_blind(self):
        result = run(CONFIG, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["business_replays"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)
        self.assertTrue(all(row["application_age_interval_ms"][0] >= 1.0 for row in result["srs_aging_rows"]))


if __name__ == "__main__":
    unittest.main()
