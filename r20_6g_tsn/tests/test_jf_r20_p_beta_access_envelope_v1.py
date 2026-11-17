import unittest
from r20_6g_tsn.research import jf_r20_p_beta_access_envelope_v1 as B


class BetaEnvelopeTests(unittest.TestCase):
    def test_binomial_prefix(self):
        rows, tail = B.binomial_prefix(10, .2, 10)
        self.assertAlmostEqual(sum(rows) + tail, 1.0, places=14)
        self.assertAlmostEqual(sum(i * p for i, p in enumerate(rows)), 2.0, places=12)

    def test_zero_probability(self):
        rows, tail = B.binomial_prefix(10000, 0, 60)
        self.assertEqual(rows[0], 1); self.assertEqual(sum(rows[1:]), 0); self.assertEqual(tail, 0)


if __name__ == '__main__': unittest.main()
