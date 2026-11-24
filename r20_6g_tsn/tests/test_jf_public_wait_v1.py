import itertools
import math
import unittest

import numpy as np

from r20_6g_tsn.research.jf_generated_count_signal_v1 import CountCostModel
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import SOURCE_FRAMES
from r20_6g_tsn.research.jf_public_wait_v1 import (
    CTUS_PER_GROUP, PublicWaitModel, _occupancy_terms, _utility_difference,
)


class PublicWaitTest(unittest.TestCase):
    def test_affine_predictor_against_all_small_population_outcomes(self):
        population = 4
        target, cell = .18, .11
        mass = (target, cell, cell, 1.-target-2*cell)
        utility = np.array([0., 1., 1.5, 1.9, 1.75])
        outcomes = []
        for choices in itertools.product(range(4), repeat=population):
            weight = math.prod(mass[choice] for choice in choices)
            occupied = int(1 in choices) + int(2 in choices)
            outcomes.append((weight, occupied, utility[choices.count(0)], 1 not in choices))
        mean = sum(w*k for w, k, _, _ in outcomes)
        base = sum(w*u for w, _, u, _ in outcomes)
        given_empty = (sum(w*u for w, _, u, empty in outcomes if empty)
                       / sum(w for w, _, _, empty in outcomes if empty))
        covariance = sum(w*(k-mean)*(u-base) for w, k, u, _ in outcomes)
        variance = sum(w*(k-mean)**2 for w, k, _, _ in outcomes)
        difference = _utility_difference(utility, population, np.array([target]), np.array([cell]))[0]
        predicted_mean, slope = _occupancy_terms(population, cell, 2, difference)
        self.assertAlmostEqual(difference, base-given_empty, places=13)
        self.assertAlmostEqual(mean, predicted_mean, places=13)
        self.assertAlmostEqual(covariance/variance, slope, places=13)

    def test_no_signal_fallback_count_bound_and_edges(self):
        calibration = {"offered_bins": [{"groups": 1, "timely": min(i, 3)}
                                        for i in range(9)]}
        for family in ("poisson", "beta"):
            model = PublicWaitModel(calibration, family)
            reference = CountCostModel(calibration, family)
            for f in (0, 1, 399, SOURCE_FRAMES, SOURCE_FRAMES+1):
                clock = reference.costs(0, 0, f, previous_epoch_count=0, mode="clock")[0]
                self.assertEqual(model.quote(f, 0, 0), (clock, clock))
                for k in (1, 2, 3):
                    low = model.quote(f, k, 0)
                    high = model.quote(f, k, k*CTUS_PER_GROUP)
                    self.assertEqual(low[0], clock)
                    self.assertEqual(high[0], clock)
                    if family == "poisson":
                        self.assertEqual(low, high)
                        self.assertEqual(low[1], clock)
                    else:
                        self.assertGreaterEqual(low[1], high[1])
            with self.assertRaises(ValueError):
                model.quote(400, 0, 1)
            bound = model.count_bound()
            if family == "poisson":
                self.assertEqual(bound["fraction_removed"], 0.)
            else:
                self.assertGreater(model.quote(400, 3, 0)[1], model.quote(400, 3, 16)[1])
                self.assertAlmostEqual(bound["fraction_removed"], .00090463, places=8)
                self.assertAlmostEqual(bound["rms_count_adjustment"], .04755, places=5)


if __name__ == "__main__":
    unittest.main()
