import unittest
from fractions import Fraction
from r20_6g_tsn.research import jf_r20_p_public_feedback_witness_v1 as P


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.config = P.T.load(P.CONFIG); self.parent = P.T.load(P.ROOT / self.config['parent'])

    def test_bank_and_resource(self):
        bank = P.action_bank(); self.assertEqual(len(bank), 26)
        self.assertTrue(all(sum(a) == 4 for a in bank))

    def test_fixed_calendar_matches_parent_indexed(self):
        fixture = {'event_deadline_periods': [1, 2], 'event_hop_counts': [1, 2], 'event_payload_bytes': 20}
        specs = P.T.technical_specs(3, 2, fixture); action = P.action_bank()[7]
        outcomes = P.T.TechnicalOutcomes(.75)
        ours = P.simulate(specs, (action,) * 4, outcomes, 5, self.parent,
                          'frequency_disjoint_coexistence', 2209)[0]
        parent = P.T.simulate_indexed(specs, action, 2209, 'frequency_disjoint_coexistence', 1,
                                      outcomes, 5, self.parent, 0)
        self.assertEqual(P.T.state_signature(ours), P.T.state_signature(parent))

    def test_feedback_has_no_hidden_population(self):
        rows = ({'window': 0, 'unit': 0, 'singleton': False, 'detected': False},)
        feedback = P.feedback_for((2, 2, 0, 0, 0, 0, 0, 0), rows)
        self.assertEqual(set(feedback[0]), {'window', 'available', 'units', 'idle_units',
                                            'singleton_units', 'collision_units', 'detected_reports'})

    def test_rule_is_deterministic_and_conserves_support(self):
        bank = P.action_bank(); base = (2, 2, 0, 0, 0, 0, 0, 0)
        feedback = tuple({'window': i, 'available': i < 2, 'units': 2 if i < 2 else 0,
                          'idle_units': 0, 'singleton_units': 0, 'collision_units': 2 if i == 1 else 0,
                          'detected_reports': 0} for i in range(8))
        a = P.FeedbackPolicy(Fraction(1, 2), bank).choose(feedback, base)
        b = P.FeedbackPolicy(Fraction(1, 2), bank).choose(feedback, base)
        self.assertEqual(a, b); self.assertLessEqual(sum(q > 0 for q in a), 2)

    def test_keyed_specs_repeat(self):
        tape = P.R.TapeRef(self.config['development_tapes']['namespace'], 0)
        self.assertEqual(P.source_specs(self.config, tape), P.source_specs(self.config, tape))

    def test_scope_is_development_only(self):
        self.assertEqual(self.config['budget']['training_updates'], 0)
        self.assertEqual(self.config['budget']['evaluation_or_confirmation_accesses'], 0)
        self.assertFalse(self.config['budget']['formal_e1a0_executed'])


if __name__ == '__main__': unittest.main()
