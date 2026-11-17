"""Synthetic mathematics and role-boundary tests, not business parameters."""
from fractions import Fraction as F
import unittest
from r20_6g_tsn.research.kj1_endpoint_credit_v1 import (
    endpoint_credit, undiscounted_returns, bind_public_vq_contract)


class EndpointTests(unittest.TestCase):
    def fixture(self):
        return {str(i): dict(token=str(i), class_id='fixture', generation_tick=0,
                            deadline_tick=deadline) for i, deadline in enumerate((2, 3, 4, 8))}

    def test_exact_deadline_late_duplicate_future_and_tail(self):
        c = endpoint_credit(self.fixture(), [('0', 2), ('0', 2), ('1', 4), ('2', 4), ('3', 9)],
                            [0, 0, 2, 2, 3], end_tick=4, denominator=4, role='EVAL/fixture')
        self.assertEqual(c.counts, (0, 1, 0, 0, 1))
        self.assertEqual(sum(c.rewards), F(1, 2))
        self.assertEqual(c.pending_future_events, 1)
        with self.assertRaises(ValueError): c.require_training_role()

    def test_missing_denominator_and_conflicting_receipt_rejected(self):
        for receipts, denom in [([], 3), ([('0', 1), ('0', 2)], 4), ([('missing', 2)], 4)]:
            with self.assertRaises(ValueError):
                endpoint_credit(self.fixture(), receipts, [0, 2], end_tick=4,
                                denominator=denom, role='TRAIN/fixture')

    def test_complete_monte_carlo_reward_redistribution_does_not_add_advantage(self):
        rewards = (F(0), F(1, 4), F(0), F(1, 4))
        dense = undiscounted_returns(rewards)
        total = sum(rewards)
        paid = F(0)
        for r, ret, value in zip(rewards, dense, (F(1, 8), F(1, 7), F(1, 6), F(1, 5))):
            self.assertEqual(ret, total - paid)
            self.assertEqual(ret - (value-paid), total-value)
            paid += r

    def test_positive_common_scalar_cannot_change_ranking(self):
        # A mathematical counterexample to 'one event-class queue adds control'.
        scores = (F(1, 5), F(3, 5), F(2, 5))
        for scale in (F(1, 2), F(1), F(10)):
            self.assertEqual(sorted(range(3), key=lambda i: scores[i]),
                             sorted(range(3), key=lambda i: scale*scores[i]))

    def test_unbound_contract_never_defaults(self):
        with self.assertRaisesRegex(ValueError, 'unbound VQ contract'):
            bind_public_vq_contract({'target': None})

    def test_private_observable_and_proxy_identity_rejected(self):
        c = dict(target=0.5, target_source='synthetic math fixture only', units='messages',
                 classes=['fixture'], clock='fixture', arrival_observable='public_expected_arrivals',
                 service_observable='public_expected_timely_completions', availability_rule='observed first',
                 identity='public_model_proxy', deadline_representation='fixture', action_coupling='fixture',
                 duplicate_rule='by identity', expiry_rule='not success', restore_rule='preserve debt')
        self.assertEqual(bind_public_vq_contract(c), c)
        for key, value in [('arrival_observable', 'private_true_birth'),
                           ('arrival_observable', 'public_confirmed_timely_completions'),
                           ('service_observable', 'public_confirmed_arrivals'),
                           ('service_observable', 'private_CQF_finish'),
                           ('service_observable', 'BSR'),
                           ('identity', 'public_confirmed_contract')]:
            with self.assertRaises(ValueError): bind_public_vq_contract(dict(c, **{key: value}))


if __name__ == '__main__': unittest.main()
