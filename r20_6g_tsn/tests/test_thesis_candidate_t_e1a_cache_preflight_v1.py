import time
import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_t_e1a_activation_screen_v1 import run as OLD
from r20_6g_tsn.research.thesis_candidate_t_e1a_cache_preflight_v1 import run as P


class CandidateTE1ACachePreflightTests(unittest.TestCase):
    def test_bindings_and_representative_coverage(self):
        self.assertEqual(P.validate_bindings(), P.SPEC["bindings"])
        profiles = P.representative_profiles()
        self.assertEqual(len(profiles), 15)
        self.assertEqual(len({profile[0] for profile in profiles}), 15)
        self.assertEqual(len({profile[1] for profile in profiles}), 15)

    def test_grouped_table_covers_all_profiles_and_matches_one_exact_value(self):
        root = S.build_root("EV_FRESH", 0)
        budget = P.Budget(time.monotonic())
        table, diagnostics = P.evaluate_all_profiles(root, 0, budget)
        self.assertEqual(len(table), 225)
        self.assertEqual(diagnostics["profiles"], 225)
        profile = P.representative_profiles()[0]
        old_budget = OLD.Budget(time.monotonic())
        self.assertEqual(table[profile], OLD.evaluate_profile(root, profile, 0, old_budget))

    def test_digest_does_not_embed_business_values(self):
        from fractions import Fraction as F
        digest = P.table_digest({(((4, 0, 0), (4, 0, 0))): (F(1), F(0), F(0), F(0), F(2))})
        self.assertEqual(len(digest), 64)
        int(digest, 16)


if __name__ == "__main__":
    unittest.main()
