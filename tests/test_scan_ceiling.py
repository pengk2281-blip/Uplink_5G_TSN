"""Tests for the ceiling exploration scanner."""

import unittest

from scan_ceiling import run_ceiling_case
from reproduction.grids import parse_int_grid
from reproduction.assumptions import fig67_profile_metadata, FIG67_ASSUMPTION_PROFILES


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


class TestOptimizedCeilingProfile(unittest.TestCase):
    def test_optimized_ceiling_profile_exists(self):
        """The optimized_ceiling profile must be registered."""
        self.assertIn("optimized_ceiling", FIG67_ASSUMPTION_PROFILES)

    def test_optimized_ceiling_metadata_has_required_fields(self):
        meta = fig67_profile_metadata("optimized_ceiling")
        self.assertEqual(meta["profile"], "optimized_ceiling")
        self.assertFalse(meta["paper_public_default"])
        self.assertIn("unpublished_assumptions", meta)
        self.assertIn("path_loss_exponent", meta)
        self.assertIn("gb_polling_ctus_per_reserved_slot", meta)
        self.assertIn("flow_type_probabilities", meta)


if __name__ == "__main__":
    unittest.main()
