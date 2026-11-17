import unittest
from fractions import Fraction

from r20_6g_tsn.research import jf_r20_vq_stagea_finiteness_preflight_v1_3 as P


class JfR20VqStageAFinitenessPreflightV13Tests(unittest.TestCase):
    def test_exact_singleton_formula(self):
        self.assertEqual(P.expected_singletons(0, 12), Fraction(0))
        self.assertEqual(P.expected_singletons(1, 12), Fraction(1))
        self.assertEqual(P.expected_singletons(2, 2), Fraction(1))

    def test_positive_retain_all_witness_for_every_finite_count(self):
        self.assertEqual(P.all_in_one_unit_probability(2, 2), Fraction(1, 2))
        for active in range(2, 20):
            self.assertGreater(P.all_in_one_unit_probability(active, 12), 0)

    def test_tail_transition_effects_are_distinct(self):
        for active in range(12, 40):
            self.assertTrue(P.adjacent_counts_have_distinct_future_effect(active, 12))

    def test_registered_contract_is_not_exactly_finite(self):
        result = P.finiteness_summary(
            P.load_service_contract(), P.load_cross_period_contract()
        )
        self.assertEqual(
            result["status"],
            "E1A_INCOMPLETE_BUDGET__UNBOUNDED_POISSON_RETRY_STATE",
        )
        self.assertFalse(result["registered_conflict"]["lossless_cap_possible"])
        self.assertFalse(result["decision"]["implement_full_finite_state_kernel_now"])
        self.assertFalse(result["decision"]["formal_stage_a_executed"])
        self.assertEqual(result["scope"]["business_objectives_evaluated"], 0)
        self.assertEqual(result["scope"]["controllers_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
