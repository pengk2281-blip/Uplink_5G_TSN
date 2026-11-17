import unittest

from r20_6g_tsn.research.jf_r20_shadow_vq_actionability_diagnostic_v1 import (
    maximum_positive_weight_margin,
    pareto_representatives,
)


class ActionabilityGeometryTests(unittest.TestCase):
    def test_dominated_and_duplicate_vectors_collapse(self):
        vectors = (
            (2, 2, 2, 2, 2),
            (1, 1, 1, 1, 1),
            (2, 2, 2, 2, 2),
        )
        self.assertEqual(pareto_representatives(vectors), (0,))
        self.assertGreater(maximum_positive_weight_margin(0, vectors), 0.0)

    def test_tradeoff_actions_are_strictly_weight_supportable(self):
        vectors = (
            (2, 0, 0, 0, 0),
            (0, 0, 0, 0, 2),
            (0, 0, 0, 0, 0),
        )
        self.assertEqual(pareto_representatives(vectors), (0, 1))
        self.assertGreater(maximum_positive_weight_margin(0, vectors), 0.0)
        self.assertGreater(maximum_positive_weight_margin(1, vectors), 0.0)


if __name__ == "__main__":
    unittest.main()
