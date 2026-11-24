"""Synthetic checks for calendar boundaries, history permissions, and signal units."""
import math
import unittest

import numpy as np

from r20_6g_tsn.research.jf_crossframe_signal_v1 import (
    COST_SCALE, SOURCE_FRAMES, _beta_group_probability, _offered_probabilities, make_clock_profile,
)


class CrossFrameSignalTest(unittest.TestCase):
    def test_exact_source_laws(self):
        self.assertAlmostEqual(sum(_beta_group_probability(f) for f in range(SOURCE_FRAMES)), 0.25)
        for family in ("beta", "poisson"):
            probabilities = _offered_probabilities(family, 400, 60)
            self.assertAlmostEqual(sum(probabilities), 1.0)
            mean = sum(k * p for k, p in enumerate(probabilities))
            target = 10000 * _beta_group_probability(400) if family == "beta" else 2.5
            self.assertAlmostEqual(mean, target)

    def test_public_mask_and_drain(self):
        profile = make_clock_profile({
            "offered_bins": [{"groups": 1, "timely": 0, "decoded": 0},
                             {"groups": 1, "timely": 1, "decoded": 1}],
            "slopes": {"poisson": {"1": {"slope": 0.25}, "2": {"slope": -1.0}}},
        }, "poisson", SOURCE_FRAMES + 2)
        mean = 1 - math.exp(-2.5)
        self.assertEqual(profile.costs[0], [0] + [round(mean*COST_SCALE)]*3)
        self.assertEqual(profile.current_costs(1, {}), profile.costs[1])
        self.assertEqual(profile.current_costs(2, {0: 1}), [round((mean + 0.25*(1-mean))*COST_SCALE)]*4)
        self.assertEqual(profile.current_costs(2, {1: 4}), [0]*4)
        self.assertTrue(np.all(profile.active[SOURCE_FRAMES] == [True, False, False, False]))
        self.assertEqual(profile.current_costs(SOURCE_FRAMES + 1, {0: 4}), [0]*4)
        with self.assertRaises(ValueError):
            profile.current_costs(0, {0: 1})
