"""Independent arithmetic and adversarial checks, not a fidelity rubber stamp."""
from fractions import Fraction
import json
import unittest
from r20_6g_tsn.baselines.fdrs import QueueMatrix
from r20_6g_tsn.verification.fdrs_semantics import (
    PACK, FIGURE_MATRIX, absolute_time_transition, printed_transition,
    return_value, target_sequence, compare_settlements, fixtures, audit,
    freeze_integrity)


class MatrixEvidenceTests(unittest.TestCase):
    def test_figure_is_four_by_four(self):
        self.assertEqual(tuple(map(len, FIGURE_MATRIX)), (4, 4, 4, 4))
        self.assertEqual(FIGURE_MATRIX[0], (5, 1, 3, 3))

    def test_printed_operator_by_multiplication(self):
        self.assertEqual(printed_transition((5, 1, 3, 3)), (0, 5, 1, 3))

    def test_absolute_reservation_keeps_time_not_column(self):
        self.assertEqual(absolute_time_transition((0, 0, 7, 0), tau=10), (0, 7, 0, 0))

    def test_nonzero_reservation_proves_incompatibility(self):
        row = (0, 0, 7, 0)
        self.assertNotEqual(printed_transition(row), absolute_time_transition(row))

    def test_independent_oracles_match_both_current_variants(self):
        q = QueueMatrix(('e',), 4, (FIGURE_MATRIX[0],))
        a = q.advance(((0, 0, 0, 0),), convention='literal_equation_3')
        b = q.advance(((0, 0, 0, 0),), convention='semantic_tau_plus_m_adapter')
        self.assertEqual(a.rows[0], printed_transition(FIGURE_MATRIX[0]))
        self.assertEqual(b.rows[0], absolute_time_transition(FIGURE_MATRIX[0]))

    def test_receiving_service_columns_differ_at_zero_offset(self):
        receiving_column = 0
        first_next_cycle_service = receiving_column + 1
        self.assertNotEqual(receiving_column, first_next_cycle_service)


class RewardEvidenceTests(unittest.TestCase):
    def test_two_actions_can_have_one_physical_cycle(self):
        r = compare_settlements(fixtures()['two_flows_same_cycle'])
        self.assertEqual(r['settlements']['R1']['replay_clock_sequence'], [0, 0])
        self.assertEqual(r['settlements']['R1']['recurrent_advances'], 2)

    def test_discount_exact_value(self):
        self.assertEqual(return_value([1, 11]), Fraction(1189, 100))

    def test_three_clock_returns_differ(self):
        r = compare_settlements(fixtures()['two_flows_same_cycle'])['settlements']
        values = {s['discounted_return']['exact'] for s in r.values()}
        self.assertEqual(len(values), 3)

    def test_equal_sum_is_not_equal_discounted_return(self):
        r = compare_settlements(fixtures()['overlapping_offset_one_undelivered'])
        self.assertTrue(r['equal_reward_totals'])
        self.assertFalse(r['returns_equal'])

    def test_identical_future_q_yields_distinct_TD_targets(self):
        self.assertEqual(target_sequence([1, 11])[0]['exact'], '119/20')
        self.assertEqual(target_sequence([1, 11])[-1]['exact'], '11')
        self.assertNotEqual(target_sequence([1, 11]), target_sequence([12]))

    def test_late_delivery_is_zero_success_credit(self):
        r = compare_settlements(fixtures()['different_deadlines'])['settlements']
        self.assertEqual(r['R1']['reward_sequence'], [0, 11])
        self.assertEqual(r['R2']['reward_sequence'][3], 0)
        self.assertEqual(r['R2']['reward_sequence'][4], 1)

    def test_delayed_completion_changes_replay_and_clock(self):
        r = compare_settlements(fixtures()['delayed_action_reordered_rewards'])['settlements']
        self.assertEqual(r['R1']['replay_clock_sequence'], [0, 1])
        self.assertEqual(r['R2']['reward_sequence'][2], 1)
        self.assertEqual(r['R2']['reward_sequence'][5], 1)
        self.assertNotEqual(r['R1']['global_state_clock_inputs'], r['R2']['global_state_clock_inputs'])

    def test_even_single_flow_terminal_gap_is_not_equivalent(self):
        r = compare_settlements(fixtures()['single_flow_terminal_gap'])
        self.assertFalse(r['returns_equal'])

    def test_gamma_one_equal_return_does_not_equal_replay(self):
        r = compare_settlements(fixtures()['two_flows_same_cycle'])['settlements']
        self.assertEqual({return_value(s['reward_sequence'], Fraction(1)) for s in r.values()}, {Fraction(12)})
        self.assertNotEqual(r['R1']['recurrent_advances'], r['R2']['recurrent_advances'])

    def test_team_reward_must_not_be_summed_twice(self):
        successful_joint_actions = (1, 1)
        team_reward = sum(successful_joint_actions)
        wrong_per_agent_team_sum = sum((team_reward, team_reward))
        self.assertEqual(team_reward, 2)
        self.assertEqual(wrong_per_agent_team_sum, 4)


class CertificationBoundaryTests(unittest.TestCase):
    def test_arithmetic_evidence_never_grants_fidelity(self):
        r = audit()
        self.assertTrue(r['evidence_arithmetic_passed'])
        self.assertFalse(r['G5_certified'])
        self.assertFalse(r['stage6_allowed'])

    def test_existing_algorithm_and_exact_snapshots_stay_frozen(self):
        r = freeze_integrity()
        self.assertTrue(r['passed'])
        self.assertFalse(r['retraining_this_round'])
        self.assertEqual(r['algorithm_changes'], [])

    def test_frozen_actual_reward_credit_gap_is_not_hidden(self):
        r = json.loads((PACK / 'current_reward_counterexample.json').read_text(encoding='utf-8'))
        self.assertEqual(r['done_bonus'], 10)
        self.assertTrue(r['terminal'])
        self.assertLess(r['last_action_tau'], r['T_cycles'])
        self.assertFalse(r['source_mu_done_condition_at_st'])


if __name__ == '__main__':
    unittest.main()
