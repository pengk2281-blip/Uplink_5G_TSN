import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import (
    inf_dl_nlos_path_loss_db,
    inf_los_path_loss_db,
    run,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"


class LinkSrsLedgerTest(unittest.TestCase):
    def test_inf_dl_nlos_is_never_below_los(self):
        for distance in (1.0, 10.0, 30.0, 75.0, 167.70509831248424):
            self.assertGreaterEqual(
                inf_dl_nlos_path_loss_db(distance, 4.0),
                inf_los_path_loss_db(distance, 4.0),
            )

    def test_primary_srs_has_expected_exact_and_exclusive_costs(self):
        result = run(CONFIG, None)
        primary = result["primary_srs"]
        self.assertEqual(primary["exact_re_equivalent_prb_symbols_per_epoch"], 12.0)
        self.assertEqual(primary["exclusive_symbol_prb_symbols_per_epoch"], 48.0)
        self.assertAlmostEqual(primary["exact_re_fraction_of_gross"], 0.015625)
        self.assertAlmostEqual(primary["exclusive_symbol_fraction_of_gross"], 0.0625)

    def test_fixed_psd_snr_is_invariant_to_profile_bandwidth(self):
        result = run(CONFIG, None)
        rows = [
            row for row in result["link_budget_rows"]
            if row["distance_2d_m"] == 75.0
            and row["path_loss_branch"] == "inf_dl_nlos_median"
            and row["shadow_fading_sigma_multiplier"] == 0.0
            and row["power_branch"] == "fixed_20mhz_psd_reference"
        ]
        self.assertEqual({row["n_prb"] for row in rows}, {4, 6, 12})
        self.assertLess(max(row["noise_limited_snr_db"] for row in rows) - min(row["noise_limited_snr_db"] for row in rows), 1e-12)

    def test_primary_exclusive_srs_packing_cost_is_exact(self):
        result = run(CONFIG, None)
        packing = result["conservative_primary_packing"]
        self.assertTrue(packing["placement_invariant"])
        self.assertEqual(packing["baseline_profiles_without_srs"], 28)
        self.assertEqual(packing["profiles_with_one_exclusive_srs_symbol"], 24)
        self.assertEqual(packing["effective_lost_prb_symbols"], 96)

    def test_contract_remains_business_blind(self):
        result = run(CONFIG, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["business_replays"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
