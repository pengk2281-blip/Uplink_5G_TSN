import json
import math
import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_rl_reconstruction_e1b_source_scale_v1 import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    binomial_expected_cap,
    conditional_value,
    incremental_loss,
    poisson_split_value,
    poisson_support,
    singleton_count_distribution,
)


class SourceScaleScreenTests(unittest.TestCase):
    def test_contract_is_bounded_and_no_training(self):
        config = json.loads(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
        self.assertEqual(config["budgets"]["training_updates"], 0)
        self.assertEqual(config["budgets"]["evaluation_tapes"], 0)
        self.assertIn("deployable DMRS choice count", config["sources"]["sixgr_work_item"]["unknowns"])

    def test_poisson_split_singleton_mean(self):
        lam = 10.0
        choices = 16
        expected = lam * math.exp(-lam / choices)
        self.assertAlmostEqual(poisson_split_value(lam, choices, 1.0, 100), expected, places=12)

    def test_conditional_occupancy_distribution(self):
        distribution = dict(singleton_count_distribution(3, 2))
        self.assertAlmostEqual(distribution[1], 0.75)
        self.assertAlmostEqual(distribution.get(0, 0.0), 0.25)
        self.assertAlmostEqual(conditional_value(3, 2, 1.0, 10), 0.75)

    def test_incremental_cost_brackets(self):
        self.assertEqual(incremental_loss(4, 1, 7, 24, "floor"), 0)
        self.assertEqual(incremental_loss(4, 1, 7, 24, "ceil"), 1)
        self.assertEqual(incremental_loss(4, 2, 14, 24, "floor"), 3)
        self.assertEqual(incremental_loss(4, 2, 14, 24, "ceil"), 4)

    def test_poisson_tail_and_binomial_cap(self):
        support, tail = poisson_support(50.0, 1e-12)
        self.assertLessEqual(tail, 1e-12)
        self.assertGreater(support[-1][0], 50)
        self.assertAlmostEqual(binomial_expected_cap(2, 0.5, 2), 1.0)

    def test_frozen_result_stops_total_opportunity_action(self):
        result = json.loads(Path(DEFAULT_OUTPUT).read_text(encoding="utf-8"))
        self.assertEqual(
            result["decision"],
            "STOP_NO_MATERIAL_SOURCE_SCALE_ACTION_VALUE_EVEN_IN_OPTIMISTIC_BOUND",
        )
        self.assertEqual(result["summary"]["material_cell_count"], 0)
        self.assertEqual(result["summary"]["max_population_oracle_gain"], 0.0)
        self.assertEqual(result["summary"]["max_unique_action_conflict_probability"], 0.0)
        self.assertEqual(result["controls"]["training_updates"], 0)
        self.assertTrue(result["controls"]["population_oracle_is_non_deployable_upper_bound"])


if __name__ == "__main__":
    unittest.main()
