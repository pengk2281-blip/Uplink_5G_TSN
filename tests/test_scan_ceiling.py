"""Tests for the ceiling exploration scanner."""

import unittest

from scan_ceiling import run_ceiling_case
from reproduction.grids import parse_int_grid


class TestCeilingCase(unittest.TestCase):
    def test_run_ceiling_case_returns_all_four_metrics(self):
        """A single ceiling case must return improvement metrics for all 4 scenarios."""
        result = run_ceiling_case(
            polling=2.0,
            flow_mix=(0.3, 0.6, 0.1),
            device_count=10000,
            num_subframes=20,
            eval_runs=1,
            seed=42,
            quiet=True,
        )
        self.assertIn("beta_light", result)
        self.assertIn("beta_heavy", result)
        self.assertIn("poisson_light", result)
        self.assertIn("poisson_heavy", result)
        for key in ("beta_light", "beta_heavy", "poisson_light", "poisson_heavy"):
            self.assertIn("value", result[key])
            self.assertIn("target", result[key])
            self.assertIn("metric_type", result[key])

    def test_run_ceiling_case_computes_hit_count(self):
        """hit_count counts scenarios within 5pp tolerance."""
        result = run_ceiling_case(
            polling=2.0,
            flow_mix=(0.3, 0.6, 0.1),
            device_count=10000,
            num_subframes=20,
            eval_runs=1,
            seed=42,
            quiet=True,
        )
        self.assertIn("hit_count", result)
        self.assertIn("norm_l1", result)
        self.assertIsInstance(result["hit_count"], int)
        self.assertGreaterEqual(result["hit_count"], 0)
        self.assertLessEqual(result["hit_count"], 4)

    def test_parse_device_grid(self):
        self.assertEqual(parse_int_grid("10000,20000,50000"), [10000, 20000, 50000])
        self.assertEqual(parse_int_grid("5000-20000:5000"), [5000, 10000, 15000, 20000])


if __name__ == "__main__":
    unittest.main()
