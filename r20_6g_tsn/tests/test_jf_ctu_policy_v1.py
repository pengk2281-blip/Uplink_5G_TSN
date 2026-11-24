import unittest

import numpy as np

from r20_6g_tsn.research.jf_ctu_policy_v1 import Policy, _busy_mean, _clock, _probabilities
from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air


def make_policy(equal=False):
    # Synthetic conditional payoff: extra receiver capacity helps only on nonempty groups.
    gains = (.10, .20, .30) if not equal else (.20, .20, .20)
    tables = {str(w): {'0': {'groups': 1, 'timely': 0},
                       '1': {'groups': 10, 'timely': round(t * 10)}}
              for w, t in zip((3, 4, 5), gains)}
    coefficients = np.zeros((3, 4, 4))
    coefficients[1, 1, 2] = 1
    model = {'offered_bins': tables, 'slopes': {'poisson': {'coefficients': coefficients.tolist()}}}
    return Policy(model, 'poisson', 1003)


class CTUPolicyTest(unittest.TestCase):
    def test_probability_clock_and_occupancy(self):
        for family in ('beta', 'poisson'):
            clock = _clock(family, 1003)
            self.assertAlmostEqual(clock.sum(), 10000.0, places=7)
            self.assertEqual(clock[0, 0], 0)
            self.assertEqual(clock[1000, 1], 0)
            self.assertGreater(clock[1000, 0], 0)
            probs = np.array(_probabilities(family, 5.0, 80))
            self.assertAlmostEqual(sum(probs), 1.0)
            self.assertAlmostEqual(sum(probs * np.arange(81)), 5.0)
            busy = 16 * sum(probs * (1 - (15/16)**np.arange(81)))
            self.assertAlmostEqual(busy, _busy_mean(family, 5.0, 4))

    def test_known_mask_and_registered_clocks(self):
        policy = make_policy()
        self.assertIsNone(policy.choose_transfer(2, [0,2], [None]*4)[0])
        obs = air.GroupObservation(1, 16, 6, 8, 2, 2, air.FRAME_NS + air.OBSERVATION_OFFSET_NS)
        transfer, audit = policy.choose_transfer(2, [0,2], [None,obs,None,None])
        self.assertEqual(transfer, (0,2))
        self.assertGreater(audit['forecast_load'][2], audit['forecast_load'][0])
        self.assertEqual(audit['previous_open_mask'], 2)
        self.assertIsNone(policy.choose_transfer(2, [0,1], [None,obs,None,None])[0])
        with self.assertRaises(ValueError):
            policy.choose_transfer(3, [0,2], [None,obs,None,None])

    def test_equal_no_transfer_and_unused_leading_offset(self):
        self.assertIsNone(make_policy(True).choose_transfer(0, range(4), [None]*4)[0])
        self.assertEqual(make_policy().choose_transfer(0, range(4), [None]*4)[0], (0,1))
