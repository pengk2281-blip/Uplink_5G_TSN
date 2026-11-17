import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import (
    cbs_bracket,
    parse_eesm_curves,
    run,
    step_bler,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_separability_v1.json"
COMPATIBILITY_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json"
LINK_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
SOURCE = ROOT / "tmp/cttc_lena_nr_v5_1/model/nr-eesm-t1.cc"


class ProfileSeparabilityTest(unittest.TestCase):
    def test_parser_recovers_known_bg2_curve(self):
        curves = parse_eesm_curves(SOURCE.read_text(encoding="utf-8"))
        sinr, bler = curves[2][0][24]
        self.assertEqual(sinr[0], -2.4986)
        self.assertEqual(bler[-1], 0.0001)

    def test_step_mapping_matches_bound_implementation_edges(self):
        curve = ((-1.0, 0.0, 1.0), (1.0, 0.5, 0.1))
        self.assertEqual(step_bler(curve, -2.0), 1.0)
        self.assertEqual(step_bler(curve, 0.5), 0.5)
        self.assertEqual(step_bler(curve, 2.0), 0.0)

    def test_cbs_bracket_has_no_post_result_gap_threshold(self):
        self.assertEqual(cbs_bracket([128, 256, 512], 300), (256, 512))
        self.assertEqual(cbs_bracket([128, 256, 512], 64), (128, 128))
        self.assertEqual(cbs_bracket([128, 256, 512], 600), (512, None))

    def test_execution_is_target_blind(self):
        result = run(CONFIG, COMPATIBILITY_CONFIG, LINK_CONFIG, None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["execution"]["channel_draws"], 0)
        self.assertEqual(result["execution"]["business_replays"], 0)
        self.assertEqual(result["execution"]["training_updates"], 0)
        self.assertGreaterEqual(result["counts"]["link_envelope_reachable_robust_unique_winner_profiles"], 2)
        self.assertGreater(result["counts"]["nontrivial_transition_points"], 0)


if __name__ == "__main__":
    unittest.main()
