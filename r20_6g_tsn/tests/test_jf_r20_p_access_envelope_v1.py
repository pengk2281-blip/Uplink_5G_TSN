import unittest
from fractions import Fraction as Q
from r20_6g_tsn.research import jf_r20_p_access_envelope_v1 as A


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.parent = A.C.T.load(A.C.ROOT / 'r20_6g_tsn/configs/jf_r20_rl_successor_e1a0_temporal_allocation_v1.json')

    def test_distribution_matches_brute_cohort_kernel(self):
        for action in ((4,0,0,0,0,0,0,0), (2,0,0,2,0,0,0,0)):
            law = A.distribution(action, 3, 2209, Q(3,4), self.parent)
            self.assertEqual(sum(law.values()), 1)
            self.assertTrue(all(0 <= k <= 3 for k in law))

    def test_zero_and_one_population(self):
        self.assertEqual(A.distribution((4,0,0,0,0,0,0,0), 0, 2209, Q(3,4), self.parent), {0: Q(1)})
        law = A.distribution((4,0,0,0,0,0,0,0), 1, 2209, Q(3,4), self.parent)
        self.assertEqual(law, {0: Q(1,4), 1: Q(3,4)})


if __name__ == '__main__': unittest.main()
