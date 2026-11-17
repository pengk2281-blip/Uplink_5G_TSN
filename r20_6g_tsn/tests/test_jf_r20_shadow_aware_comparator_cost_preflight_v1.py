import unittest

from r20_6g_tsn.research.jf_r20_shadow_aware_comparator_cost_preflight_v1 import (
    _agreement,
)


class ShadowAwareComparatorCostPreflightTests(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(_agreement((1, 2, 3), (1, 0, 3)), 2 / 3)

    def test_agreement_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            _agreement((), ())
        with self.assertRaises(ValueError):
            _agreement((1,), (1, 2))


if __name__ == "__main__":
    unittest.main()
