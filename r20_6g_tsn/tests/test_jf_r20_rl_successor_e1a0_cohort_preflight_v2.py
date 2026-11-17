import unittest
from fractions import Fraction as Q
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_cohort_preflight_v2 as C


class CohortKernelTests(unittest.TestCase):
    def test_single_unit_collision_and_singleton(self):
        self.assertEqual(dict(C.success_count_law(2, 1, Q(3, 4))), {0: Q(1)})
        self.assertEqual(dict(C.success_count_law(1, 1, Q(3, 4))), {0: Q(1, 4), 1: Q(3, 4)})

    def test_labeled_enumeration_and_grouped_law(self):
        for sizes in ((0, 0), (1, 2), (2, 2), (1, 1, 1)):
            for q in (1, 2, 4):
                self.assertEqual(C.cohort_success_law(sizes, q, Q(3, 4)), C.brute_success_law(sizes, q, Q(3, 4)))

    def test_timer_boundary_expiry_and_no_cb(self):
        row = C.Cohort('e', 0, 100, 0, False, 1)
        first = dict(C.cb_transition((row,), 10, 20, 5, 1, Q(0)))
        state = next(iter(first))
        self.assertEqual(state[0].ready, 25)
        self.assertFalse(next(iter(dict(C.cb_transition(state, 24, 26, 5, 1, Q(1)))))[0].reported)
        self.assertTrue(next(iter(dict(C.cb_transition(state, 25, 27, 5, 1, Q(1)))))[0].reported)
        self.assertEqual(C.cb_transition(state, 100, 102, 5, 1, Q(1)), (((), Q(1)),))
        self.assertEqual(C.cb_transition(state, 25, 27, 5, 0, Q(1)), ((state, Q(1)),))

    def test_cache_key_includes_counts_q_and_p(self):
        for args in (((1, 1), 2, Q(1)), ((1, 1), 1, Q(1)), ((1, 1), 2, Q(0)), ((2, 1), 2, Q(1))):
            self.assertEqual(C.cohort_success_law(*args), C.brute_success_law(*args))

    def test_endpoint_cache_counterexample(self):
        parent = C.T.load(C.ROOT / C.T.load(C.CONFIG)['parent_contract'])
        examples = C.cache_counterexamples(parent)
        self.assertTrue(all(row['counterexample_confirmed'] for row in examples.values()))
        rows = examples['same_retry_and_lane_different_complete_endpoint']['outcomes']
        self.assertEqual(rows[0]['delivery_tick'], 30720)
        self.assertIsNone(rows[1]['delivery_tick'])


if __name__ == '__main__':
    unittest.main()
