import json
import unittest
from fractions import Fraction
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import (
    calculate_tbs,
    code_block_segmentation,
    parse_eesm_cbs,
    run,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json"
EESM = ROOT / "tmp/cttc_lena_nr_v5_1/model/nr-eesm-t1.cc"


class ProfileCompatibilityTest(unittest.TestCase):
    def test_current_12rb_2symbol_mcs12_exact_tbs(self):
        tbs, n_info = calculate_tbs(216, 4, 434)
        self.assertEqual(n_info, Fraction(46872, 128))
        self.assertEqual(tbs, 368)

    def test_small_tbs_table_quantization(self):
        self.assertEqual(calculate_tbs(12, 2, 120)[0], 24)

    def test_code_block_segmentation_current_profile(self):
        self.assertEqual(code_block_segmentation(368, 2), (520, 1, 392))

    def test_eesm_parser_has_all_mcs_and_real_small_packet_curves(self):
        curves = parse_eesm_cbs(EESM.read_text(encoding="utf-8"))
        self.assertEqual(set(curves), {1, 2})
        self.assertEqual(set(curves[1]), set(range(29)))
        self.assertEqual(set(curves[2]), set(range(29)))
        self.assertIn(24, curves[2][12])

    def test_preflight_preserves_ledger_and_has_no_business_outputs(self):
        result = run(CONFIG, None)
        self.assertTrue(all(profile["gross_prb_symbols"] == 24 for profile in result["profiles"]))
        self.assertEqual(result["invariants"]["business_replays"], 0)
        self.assertEqual(result["invariants"]["training_updates"], 0)
        forbidden = {"reward", "timely_rate", "deadline_success", "policy"}
        self.assertTrue(all(not (forbidden & set(profile)) for profile in result["profiles"]))


if __name__ == "__main__":
    unittest.main()
