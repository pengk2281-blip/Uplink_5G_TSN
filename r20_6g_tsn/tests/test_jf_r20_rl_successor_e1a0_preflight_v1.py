import json
import unittest
from pathlib import Path

from r20_6g_tsn.research.jf_r20_rl_successor_e1a0_preflight_v1 import (
    DEFAULT_CONFIG,
    lane_profile,
    response_equivalence_classes,
    retry_sequence,
    weak_compositions,
)


class TemporalAllocationPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))

    def test_registered_template_count(self):
        templates = tuple(weak_compositions(4, 8))
        self.assertEqual(len(templates), 330)
        self.assertTrue(all(len(item) == 8 and sum(item) == 4 for item in templates))

    def test_lane_profiles_use_exact_window_packing(self):
        packed = (4, 0, 0, 0, 0, 0, 0, 0)
        spread = (1, 1, 1, 1, 0, 0, 0, 0)
        self.assertEqual(lane_profile(packed, 1, "frequency_disjoint_coexistence"), (3, 4, 4, 4, 4, 4, 4, 4))
        self.assertEqual(lane_profile(spread, 2, "frequency_disjoint_coexistence"), (3, 3, 3, 3, 4, 4, 4, 4))
        self.assertEqual(lane_profile(packed, 1, "conservative_cb_exclusive"), (0, 4, 4, 4, 4, 4, 4, 4))

    def test_response_classes_cover_registered_range(self):
        classes = response_equivalence_classes(self.config)
        self.assertEqual(classes[0][0], 1)
        self.assertEqual(classes[-1][1], 153600)
        self.assertTrue(all(left == right + 1 for (_, right), (left, _) in zip(classes, classes[1:])))

    def test_retry_sequence_respects_timer_and_active_windows(self):
        template = (1, 1, 1, 1, 0, 0, 0, 0)
        fast = retry_sequence(template, self.config, 1)
        slow = retry_sequence(template, self.config, 10000)
        self.assertGreater(len(fast), len(slow))
        self.assertTrue(all(index % 8 < 4 for index in fast))

    def test_contract_has_no_training_authority(self):
        self.assertEqual(self.config["budget"]["training_updates"], 0)
        self.assertEqual(self.config["budget"]["evaluation_or_confirmation_accesses"], 0)
        self.assertIsNone(self.config["budget"]["formal_cap_seconds"])


if __name__ == "__main__":
    unittest.main()

