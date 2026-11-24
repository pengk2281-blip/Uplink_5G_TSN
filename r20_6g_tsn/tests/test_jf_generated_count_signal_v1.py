"""Synthetic checks of cumulative-count, carry-over and end-of-source conditioning."""
from math import comb, exp
import unittest

import numpy as np

from r20_6g_tsn.research.jf_crossframe_signal_v1 import COST_SCALE, make_clock_profile
from r20_6g_tsn.research.jf_generated_count_signal_v1 import CountCostModel
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import EVENT_DEVICES, SOURCE_FRAMES


class CountCostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The empty second bin should borrow n=1 (a tie with the n=3 bin).
        cls.model = {"offered_bins": [{"groups": 2, "timely": 0, "decoded": 0},
                                      {"groups": 2, "timely": 1, "decoded": 2},
                                      {"groups": 0, "timely": 0, "decoded": 0},
                                      {"groups": 2, "timely": 4, "decoded": 6}],
                     "slopes": {"beta": {}, "poisson": {}}}
        cls.beta = CountCostModel(cls.model, "beta")
        cls.poisson = CountCostModel(cls.model, "poisson")

    def test_full_window_equals_original_clock_when_prefix_empty(self):
        for family, model in (("beta", self.beta), ("poisson", self.poisson)):
            old = make_clock_profile(self.model, family, SOURCE_FRAMES + 3)
            for mode in ("clock", "remaining", "carry", "both"):
                costs = model.window_costs(0, 0, SOURCE_FRAMES + 3, previous_epoch_count=0, mode=mode)
                np.testing.assert_array_equal(costs, old.costs)

    def test_future_finite_population_and_carry_are_separate_inputs(self):
        # At f=999 all future generation comes from epoch 999 alone; its four
        # phases share the seven remaining events. Prior epoch total is three.
        f, cnt = SOURCE_FRAMES - 1, EVENT_DEVICES - 7
        options = dict(previous_epoch_count=3, mode="both")
        self.assertEqual(self.beta.offered_means(f, cnt, f, **options), (.75, 1.75, 1.75, 1.75))
        self.assertEqual(self.beta.offered_means(f, cnt, f + 1, **options), (1.75, 0., 0., 0.))
        ys = [0., .5, .5, 2.]
        def exact_cost(trials):
            mean = sum(comb(trials, n) * .25**n * .75**(trials - n) * ys[min(n, 3)]
                       for n in range(trials + 1))
            return round(mean * COST_SCALE)
        self.assertEqual(self.beta.costs(f, cnt, f, **options),
                         (exact_cost(3), exact_cost(7), exact_cost(7), exact_cost(7)))
        arms = {m:self.beta.window_costs(f, cnt, f+2, previous_epoch_count=3, mode=m)
                for m in ("clock", "remaining", "carry", "both")}
        np.testing.assert_array_equal(arms["both"] - arms["clock"],
                                      arms["carry"] - arms["clock"] + arms["remaining"] - arms["clock"])
        self.assertEqual(arms["remaining"][0, 0], arms["clock"][0, 0])
        np.testing.assert_array_equal(arms["clock"][1], arms["carry"][1])

    def test_poisson_past_epoch_contains_an_already_generated_group(self):
        for total in (7, 12500):
            args = dict(previous_epoch_count=6)
            baseline = self.poisson.window_costs(982, total, 985, mode="clock", **args)
            remaining = self.poisson.window_costs(982, total, 985, mode="remaining", **args)
            both = self.poisson.window_costs(982, total, 985, mode="both", **args)
            carry = self.poisson.window_costs(982, total, 985, mode="carry", **args)
            np.testing.assert_array_equal(baseline, remaining)
            np.testing.assert_array_equal(both, carry)
            np.testing.assert_array_equal(both[1:], baseline[1:])
            self.assertEqual(self.poisson.offered_means(982, total, 982, mode="carry", **args),
                             (1.5, 2.5, 2.5, 2.5))
            # Direct zero/one/two and tail probabilities for Poisson(2.5).
            p0 = exp(-2.5)
            p12 = p0*(2.5 + 2.5**2/2)
            self.assertEqual(baseline[0,0], round((.5*p12 + 2.*(1-p0-p12))*COST_SCALE))

    def test_drain_and_invalid_counts(self):
        f = SOURCE_FRAMES
        for family, count in ((self.beta, EVENT_DEVICES), (self.poisson, 10020)):
            kwargs = dict(previous_epoch_count=4, mode="both")
            self.assertEqual(family.offered_means(f, count, f, **kwargs), (1., 0., 0., 0.))
            self.assertEqual(family.costs(f+1, count, f+1, previous_epoch_count=0, mode="both"), (0,)*4)
        for f, c, d in ((0, 1, 0), (1, 3, 1), (33, 5, 6), (1000, 9999, 0), (1001, 10000, 1)):
            with self.assertRaises(ValueError):
                self.beta.costs(f, c, f, previous_epoch_count=d, mode="both")
        with self.assertRaises(ValueError):
            self.beta.costs(10, 100, 9, previous_epoch_count=2, mode="both")
