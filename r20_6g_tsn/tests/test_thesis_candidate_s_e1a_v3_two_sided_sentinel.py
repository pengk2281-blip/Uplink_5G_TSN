from fractions import Fraction as F
import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v3_two_sided_sentinel import run as V3


class CandidateSV3TwoSidedSentinelTests(unittest.TestCase):
    def test_equal_business_vector_is_exact_frontier_stop(self):
        baseline = (F(9, 10), F(4, 5), F(3, 2), F(3, 5), F(8))
        optimum = baseline[:4] + (F(7),)
        self.assertEqual(V3.classify_vectors(baseline, optimum), V3.STOP_EXACT_FRONTIER)

    def test_strict_protected_dominance_is_positive_witness(self):
        baseline = (F(9, 10), F(4, 5), F(3, 2), F(3, 5), F(8))
        optimum = (F(9, 10), F(4, 5), F(8, 5), F(3, 5), F(9))
        self.assertEqual(V3.classify_vectors(baseline, optimum), V3.POSITIVE_ONE_ROOT)

    def test_incomparable_business_vector_closes_investment(self):
        baseline = (F(9, 10), F(4, 5), F(3, 2), F(3, 5), F(8))
        optimum = (F(1), F(4, 5), F(3, 2), F(1, 2), F(7))
        self.assertEqual(V3.classify_vectors(baseline, optimum), V3.CLOSE_INCOMPARABLE)

    def test_reused_optimized_branch_matches_all_registered_root_branches(self):
        self.assertEqual(V3.V2.equivalence_preflight(), 211)

    def test_v3_has_independent_artifact_and_protocol_paths(self):
        self.assertIn("v3_two_sided_sentinel", str(V3.OUT))
        self.assertTrue(V3.PROTOCOL.is_file())
        self.assertNotEqual(V3.OUT, V3.V2.OUT)


if __name__ == "__main__":
    unittest.main()
