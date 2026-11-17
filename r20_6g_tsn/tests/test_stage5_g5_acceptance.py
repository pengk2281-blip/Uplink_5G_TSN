"""Adversarial tests for the explicit gate revision, not algorithm changes."""
import copy
import json
import unittest
from r20_6g_tsn.verification.g5_paper_readiness import (
    WORKSPACE, declaration_checks, replay_projection, read)


class PaperAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.policy = read(WORKSPACE / 'configs/g5_acceptance_v2.json')
        self.declaration = read(WORKSPACE / 'configs/g5_paper_baseline_declaration.json')
        self.inventory = read(WORKSPACE / 'baselines/inventory.json')
        self.fidelity = read(WORKSPACE / 'artifacts/stage5/core_fidelity/fidelity_review.json')

    def checks(self):
        return declaration_checks(self.policy, self.declaration, self.inventory, self.fidelity)

    def test_unverified_author_axis_can_be_transparent_paper_baseline(self):
        self.assertFalse(self.fidelity['certified'])
        self.assertTrue(all(self.checks().values()))

    def test_official_or_equivalence_overclaims_rejected(self):
        for key in ('official_implementation', 'author_faithful_claimed',
                    'reward_timing_equivalent', 'source_results_reproduced',
                    'claims_robust_to_reward_clock', 'R2_R3_trained_or_certified'):
            with self.subTest(key=key):
                d = copy.deepcopy(self.declaration); d[key] = True
                self.assertFalse(all(declaration_checks(self.policy, d, self.inventory, self.fidelity).values()))

    def test_matrix_branch_cannot_be_removed(self):
        self.declaration['matrix_branches'] = ['interpretation_B']
        self.assertFalse(self.checks()['both_source_conflict_branches'])

    def test_known_reward_condition_deviation_cannot_be_hidden(self):
        self.declaration['known_reward_deviation_acknowledged'] = False
        self.assertFalse(self.checks()['known_non_equivalent_credit_disclosed'])

    def test_R2_clock_cannot_use_frozen_R1_acceptance(self):
        self.declaration['reward_clock'] = 'R2'
        self.assertFalse(self.checks()['frozen_R1_last_checkpoint_not_performance_selected'])

    def test_performance_selected_branch_rejected(self):
        self.declaration['performance_branch_selection'] = True
        self.assertFalse(self.checks()['conditional_identity_and_no_overclaims'])

    def test_best_checkpoint_selection_not_authorized(self):
        self.declaration['checkpoint_selection'] = 'best'
        self.assertFalse(self.checks()['frozen_R1_last_checkpoint_not_performance_selected'])

    def test_components_do_not_satisfy_full_control_requirement(self):
        for b in self.inventory['baselines']:
            if b['name'] == 'FDRS': b['full_policy'] = False
        self.assertFalse(self.checks()['full_core_policy_not_components'])

    def test_missing_and_unreviewed_assumptions_rejected(self):
        original = copy.deepcopy(self.declaration['assumptions'])
        for change in ('missing', 'extra', 'empty'):
            self.declaration['assumptions'] = copy.deepcopy(original)
            if change == 'missing': del self.declaration['assumptions']['reward_credit_terminal']
            if change == 'extra': self.declaration['assumptions']['new_reward'] = 'unreviewed'
            if change == 'empty': self.declaration['assumptions']['episode_clock'] = ''
            with self.subTest(change=change):
                self.assertFalse(self.checks()['all_assumptions_registered'])

    def test_future_information_permission_rejected(self):
        self.declaration['future_information_allowed'] = True
        self.assertFalse(self.checks()['conditional_identity_and_no_overclaims'])

    def test_traceability_remains_required(self):
        self.fidelity['reward_algebra_traceable'] = False
        self.assertFalse(self.checks()['public_component_traceability'])

    def test_wrong_rule_or_removed_hard_requirement_rejected(self):
        self.policy['rule_id'] = 'G5'
        self.assertFalse(self.checks()['explicit_version_route_authorization'])
        del self.policy['requirements']['all_generated_packet_denominator']
        self.assertFalse(self.checks()['all_hard_requirements_retained'])

    def test_paper_gate_does_not_authorize_stage6(self):
        self.policy['stage6_start_authorized_this_round'] = True
        self.assertFalse(self.checks()['author_axis_separate_stage6_not_authorized'])

    def test_only_CPU_costs_omitted_from_replay(self):
        a = {'decisions': [{'tick': 1, 'packet': 'a', 'cpu_ns': 50}],
             'metrics': {'generated': 2, 'on_time': 1}, 'decision_cost': {'cpu_ns': 50}}
        b = copy.deepcopy(a); b['decisions'][0]['cpu_ns'] = 999; b['decision_cost'] = {}
        self.assertEqual(replay_projection(a), replay_projection(b))
        for section, key, value in (('metrics', 'generated', 1), ('metrics', 'on_time', 2)):
            c = copy.deepcopy(b); c[section][key] = value
            self.assertNotEqual(replay_projection(a), replay_projection(c))
        b['decisions'][0]['tick'] += 1
        self.assertNotEqual(replay_projection(a), replay_projection(b))

    def test_json_representation_normalization_preserves_decisions(self):
        live = {'context': {'ids': ('a', 'b')}, 'tick': 30720}
        stored = {'context': {'ids': ['a', 'b']}, 'tick': 30720}
        self.assertEqual(replay_projection(json.loads(json.dumps(live))), replay_projection(stored))
        stored['context']['ids'].reverse()
        self.assertNotEqual(replay_projection(json.loads(json.dumps(live))), replay_projection(stored))


if __name__ == '__main__':
    unittest.main()
