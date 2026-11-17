import json
import unittest
from fractions import Fraction
from pathlib import Path

from r20_6g_tsn.research.jf_r20_rl_reconstruction_e1a_three_epoch_v1 import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    normalize,
    serve,
    singleton_success_distribution,
    solve_cell,
)


class ReconstructionThreeEpochTests(unittest.TestCase):
    def test_contract_is_no_training_and_hides_population(self):
        config = json.loads(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
        self.assertEqual(config["budgets"]["training_updates"], 0)
        self.assertIn("true hidden population", config["observation"]["forbidden"])
        self.assertTrue(config["gates"]["no_rl_dominance_requirement"])

    def test_singleton_distribution_exact(self):
        distribution = singleton_success_distribution(3, 2, Fraction(1))
        self.assertEqual(distribution, {0: Fraction(1, 4), 1: Fraction(3, 4)})
        self.assertEqual(sum(distribution.values()), 1)
        self.assertNotIn(2, singleton_success_distribution(1, 2, Fraction(1)))

    def test_high_cb_action_consumes_one_data_tb(self):
        low = serve(2, 1, Fraction(0), Fraction(1, 4), True)
        high = serve(2, 2, Fraction(0), Fraction(1, 4), True)
        self.assertEqual(low.event_delivered + low.periodic_delivered, 2)
        self.assertEqual(high.event_delivered + high.periodic_delivered, 1)

    def test_solver_returns_causal_comparators(self):
        result = solve_cell(Fraction(1, 2), Fraction(3, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 2))
        self.assertIn(result["exact"]["q0"], (1, 2))
        self.assertGreaterEqual(result["exact"]["value"], result["fixed"]["value"])
        self.assertGreaterEqual(result["exact"]["value"], result["myopic"]["value"])

    def test_frozen_result_keeps_scope_and_passes_all_structural_gates(self):
        result = json.loads(Path(DEFAULT_OUTPUT).read_text(encoding="utf-8"))
        self.assertEqual(
            result["decision"],
            "PASS_STRICT_DYNAMIC_NONMYOPIC_AND_VQ_ACTION_VALUE__ALLOW_SOURCE_SCALE_MAPPING",
        )
        self.assertGreater(result["summary"]["strict_dynamic_value_cell_count"], 0)
        self.assertGreater(result["summary"]["strict_nonmyopic_value_cell_count"], 0)
        self.assertGreater(result["summary"]["vq_first_action_flip_group_count"], 0)
        self.assertEqual(result["controls"]["training_updates"], 0)
        self.assertEqual(result["controls"]["evaluation_tapes"], 0)
        self.assertEqual(result["controls"]["confirmation_tapes"], 0)
        self.assertTrue(result["controls"]["all_probabilities_exact_rational"])
        self.assertTrue(result["controls"]["complete_message_cqf_endpoint"])


if __name__ == "__main__":
    unittest.main()
