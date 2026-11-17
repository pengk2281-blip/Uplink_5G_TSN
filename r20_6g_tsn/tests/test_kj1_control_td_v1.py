"""Synthetic arithmetic/causality checks only, no model construction/training."""
from fractions import Fraction as F
import math
import unittest
from r20_6g_tsn.research.kj1_control_td_v1 import (
    group_control_occasions, td0_targets, joint_clipped_objective, require_training_role)


class ControlTDTests(unittest.TestCase):
    def test_same_tick_sequence_reward_and_joint_probability(self):
        rows = [dict(tick=0, used=0, kind='small', log_prob=math.log(.5)),
                dict(tick=0, used=1, kind='full', log_prob=math.log(.25)),
                dict(tick=0, used=2, kind='advance', log_prob=math.log(.5)),
                dict(tick=2, used=0, kind='advance', log_prob=0.)]
        groups = group_control_occasions(rows, [0, 0, F(1, 4), F(1, 2)], end_tick=4)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].indices, (0, 1, 2))
        self.assertEqual(groups[0].reward, F(1, 4))
        self.assertAlmostEqual(math.exp(groups[0].log_prob), .5*.25*.5)
        self.assertEqual(sum(g.reward for g in groups), F(3, 4))
        self.assertEqual((groups[0].terminal, groups[1].terminal), (False, True))
        self.assertEqual(groups[-1].next_tick, 4)

    def test_eight_commits_and_sole_advance_without_probability_log(self):
        rows = [dict(tick=0, used=i, kind='small') for i in range(8)]
        rows.append(dict(tick=0, used=8, kind='advance'))
        grouped = group_control_occasions(rows, end_tick=2)
        self.assertEqual(grouped[0].dg_count, 8)
        self.assertIsNone(grouped[0].log_prob)
        self.assertEqual(grouped[0].reward, 0)

    def test_missing_advance_or_ninth_commit_rejected(self):
        bad_logs = [
            [dict(tick=0, kind='full')],
            [dict(tick=0, kind='advance'), dict(tick=0, kind='full'), dict(tick=0, kind='advance')],
            [dict(tick=0, kind='small') for _ in range(9)]+[dict(tick=0, kind='advance')],
        ]
        for rows in bad_logs:
            with self.assertRaises(ValueError): group_control_occasions(rows, end_tick=2)

    def test_missing_probability_or_bad_used_counter_rejected(self):
        with self.assertRaises(ValueError):
            group_control_occasions([dict(tick=0, kind='full', log_prob=-1.),
                                     dict(tick=0, kind='advance')], end_tick=2)
        with self.assertRaises(ValueError):
            group_control_occasions([dict(tick=0, kind='advance', used=1)], end_tick=2)

    def test_td0_local_bootstrap_and_actual_terminal(self):
        targets, advantage = td0_targets([F(1, 4), 0], [F(1, 8), F(1, 10)], [False, True])
        self.assertEqual(targets, (F(7, 20), F(0)))
        self.assertEqual(advantage, (F(9, 40), -F(1, 10)))
        mc = (F(1, 4)-F(1, 8), -F(1, 10))
        self.assertNotEqual(advantage, mc)
        for terminals in ([False, False], [True, True]):
            with self.assertRaises(ValueError): td0_targets([1, 0], [0, 0], terminals)

    def test_joint_ratio_and_single_clip(self):
        old = [math.log(.5), math.log(.5), 0.]
        new = [math.log(.7), math.log(.6), 0.]
        answer = joint_clipped_objective(new, old, 2., clip_epsilon=.2)
        self.assertAlmostEqual(answer['ratio'], (.7/.5)*(.6/.5))
        self.assertAlmostEqual(answer['clipped_ratio'], 1.2)
        self.assertAlmostEqual(answer['policy_loss'], -2.4)
        negative = joint_clipped_objective(new, old, -2., clip_epsilon=.2)
        self.assertAlmostEqual(negative['policy_loss'], 2.*1.68)

    def test_eval_cannot_be_training_role(self):
        require_training_role('TRAIN/synthetic')
        for role in ('EVAL/0', '', None):
            with self.assertRaises(ValueError): require_training_role(role)


if __name__ == '__main__': unittest.main()
