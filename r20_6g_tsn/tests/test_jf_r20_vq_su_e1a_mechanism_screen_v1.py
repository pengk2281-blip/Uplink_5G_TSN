import unittest
from fractions import Fraction

from r20_6g_tsn.research import jf_r20_vq_su_e1a_mechanism_screen_v1 as S


class JfR20VqSuE1aMechanismScreenV1Tests(unittest.TestCase):
    def test_singleton_distribution_is_exact(self):
        self.assertEqual(S.singleton_distribution(0, 4), {0: 1.0})
        self.assertEqual(S.singleton_distribution(1, 4), {1: 1.0})
        self.assertEqual(S.singleton_distribution(2, 1), {0: 1.0})
        self.assertAlmostEqual(sum(S.singleton_distribution(8, 7).values()), 1.0)
        for n, g in ((3, 2), (8, 7), (25, 48)):
            expected = n * (1.0 - 1.0 / g) ** (n - 1)
            observed = sum(
                singletons * probability
                for singletons, probability in S.singleton_distribution(n, g).items()
            )
            self.assertAlmostEqual(observed, expected, places=12)

    def test_capped_binomial_edges(self):
        self.assertEqual(S.expected_capped_binomial(5, Fraction(1), 3), 3.0)
        self.assertEqual(S.expected_capped_binomial(5, Fraction(0), 3), 0.0)
        self.assertAlmostEqual(S.expected_capped_binomial(2, Fraction(1, 2), 5), 1.0)
        self.assertAlmostEqual(
            S.expected_immediate_completions(
                1, 4, Fraction(1, 2), Fraction(1, 2), 1
            ),
            0.25,
        )

    def test_registered_geometry_counts(self):
        for branch in (
            "frequency_disjoint_coexistence",
            "conservative_cb_exclusive",
        ):
            self.assertEqual(len(S.geometry_actions(S.service_contract_for_branch(branch))), 72)

    def test_screen_has_no_training_or_evaluation_access(self):
        result = S.run_screen()
        self.assertEqual(result["cell_count"], 100)
        self.assertEqual(result["controls"]["evaluation_tape_accesses"], 0)
        self.assertEqual(result["controls"]["controllers_evaluated"], 0)
        self.assertEqual(result["controls"]["training_updates"], 0)
        self.assertIn("not_established", result["claim_boundary"])


if __name__ == "__main__":
    unittest.main()
