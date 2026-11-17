import unittest
from fractions import Fraction as Q
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_bound_preflight_v1 as B


class BoundTests(unittest.TestCase):
    def setUp(self):
        self.config = B.T.load(B.CONFIG)
        self.parent = B.T.load(B.ROOT / self.config['parent_contract'])
        self.actions = tuple(tuple(a) for a in self.config['templates'])

    def test_original_complete_endpoint_reference(self):
        for branch in self.config['branches']:
            B.deterministic_endpoint_check(self.parent, branch)

    def test_pending_action_changes_value(self):
        spec = (B.T.BASE.MessageSpec('e', 'E', 'event', 30720, 61440, 20, 2),)
        k = B.Kernel(spec, self.parent, self.config['branches'][0], 1, Q(1))
        _, lag = B.solver(k, self.actions, (Q(0),) * 4)
        self.assertGreater(lag(1, k.initial(), self.actions[0]), lag(1, k.initial(), self.actions[-1]))

    def test_next_action_is_chosen_before_current_noise(self):
        kernels = [B.Kernel(B.specs_for(atom), self.parent, self.config['branches'][0], 1, Q(3, 4))
                   for atom in self.config['scenario_atoms']]
        calendars = [{a: k.calendar(a) for a in B.itertools.product(self.actions, repeat=2)} for k in kernels]
        s0, fixed, lag, relaxed = B.hierarchy(kernels, (Q(1, 2), Q(1, 2)), self.actions, calendars, (Q(0),) * 4)
        self.assertEqual((s0, fixed, lag), (Q(1671, 1024),) * 3)
        self.assertEqual(relaxed, Q(1731, 1024))
        self.assertGreater(relaxed, lag)  # Wrong E[max] in delayed recursion fails this regression.

    def test_gateway_history_and_ready_are_in_state(self):
        spec = (B.T.BASE.MessageSpec('e', 'E', 'event', 0, 30720, 20, 2),)
        k = B.Kernel(spec, self.parent, self.config['branches'][0], 1, Q(1))
        self.assertNotEqual(k.endpoint(((True, 1, 100),)), k.endpoint(((True, 1, 30000),)))
        self.assertNotEqual(k.transition(0, ((True, 1, -1),), self.actions[0]),
                            k.transition(0, ((True, 30720, -1),), self.actions[0]))

    def test_multiplier_sign_and_per_flow_protection(self):
        with self.assertRaises(ValueError):
            B.weighted((1, 0, 1, 0, 0), (Q(-1), Q(0), Q(0), Q(0)))
        # Protecting A0 cannot be cancelled by a surplus in A1.
        self.assertNotEqual(B.weighted((1, 1, 0, 0, 0), (Q(1), Q(0), Q(0), Q(0))),
                            B.weighted((1, 0, 1, 0, 0), (Q(1), Q(0), Q(0), Q(0))))

    def test_dual_bound_on_explicit_tradeoff_vectors(self):
        # Algebraic fixture, not wireless evidence: A1 surplus does not excuse A0 loss.
        values = ((Q(1), Q(1), Q(1), Q(0), Q(0)), (Q(3), Q(0), Q(2), Q(0), Q(0)))
        b = (Q(1), Q(1), Q(0), Q(0))
        weights = (Q(2), Q(0), Q(0), Q(0))
        upper = max(B.weighted(v, weights) for v in values) - sum(x * y for x, y in zip(weights, b))
        feasible = [v for v in values if all(x >= y for x, y in zip(v[1:], b))]
        self.assertEqual(upper, Q(1))
        self.assertTrue(all(v[0] <= upper for v in feasible))

    def test_state_budget_is_not_scientific_failure(self):
        k = B.Kernel(B.specs_for('two_events_at_zero'), self.parent, self.config['branches'][0], 1, Q(1), limit=0)
        with self.assertRaises(TimeoutError):
            k.transition(0, k.initial(), self.actions[0])

    def test_scope_and_full_deadline_horizon(self):
        self.assertFalse(self.config['test_scope']['formal_a0_execution'])
        self.assertEqual(len(self.actions), 3)
        self.assertEqual(self.parent['action']['template_count'], 330)
        for atom in self.config['scenario_atoms']:
            self.assertTrue(all(s.deadline_tick <= self.config['epochs'] * 30720 for s in B.specs_for(atom)))


if __name__ == '__main__':
    unittest.main()
