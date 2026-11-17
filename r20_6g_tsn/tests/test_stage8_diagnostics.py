"""Diagnostic claims must survive objective, causality and repeat controls."""
from dataclasses import replace
import json
import unittest

from r20_6g_tsn.experiments.stage8_diagnostics import (
    CONFIG, OUT, PACK, capture, counterfactual, diagnostic_cases, feature_audit,
    history_scenario, identifiability, intervene, pause_at_probe,
    run_episode, first_legal, debt_priority)
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.mechanisms.vq_environment import VQEnvironment
from r20_6g_tsn.experiments.stage8_protocol import settings
from r20_6g_tsn.model.config import load_model_config


class MechanismDiagnosisTests(unittest.TestCase):
    def test_static_extra_features_independently_reconstructed_from_base(self):
        result = feature_audit()
        self.assertEqual(result['candidate_checks'], 670)
        self.assertEqual(result['mismatches'], [])

    def test_identifiability_depends_on_stated_objective(self):
        result = identifiability()
        self.assertTrue(result['identical_instantaneous_31_mask_ids_tick'])
        self.assertTrue(result['different_optimal_action_for_worst_debt'])
        self.assertFalse(result['different_optimal_action_for_base_reward'])
        self.assertEqual(result['left']['best_worst_debt_actions'], [1])
        self.assertEqual(result['right']['best_worst_debt_actions'], [2])

    def test_debt_intervention_does_not_change_mask_time_or_physical_features(self):
        _, observation = pause_at_probe(True)
        modified = intervene(observation, 0, 14.4)
        self.assertEqual(observation.features[:31], modified.features[:31])
        self.assertEqual(observation.action_mask, modified.action_mask)
        self.assertEqual(observation.tick, modified.tick)
        self.assertEqual(observation.candidate_ids, modified.candidate_ids)
        differences = {i for i, (a, b) in enumerate(zip(observation.features, modified.features)) if a != b}
        self.assertLessEqual(differences, {32, 33, 36})

    def test_future_probe_failures_do_not_change_current_debt_or_observation(self):
        observations = []
        for success in (True, False):
            s = history_scenario(True)
            s = replace(s, outcomes=tuple((pid, (success, success) if pid.startswith('probe') else outcomes)
                                        for pid, outcomes in s.outcomes))
            e = VQEnvironment(load_model_config(), 'C', settings())
            o, _ = e.reset(s)
            while 'probe_a' not in o.candidate_ids:
                o, _, done, _, _ = e.step(1 if o.candidate_ids else 0)
                self.assertFalse(done)
            observations.append(o)
        self.assertEqual(*observations)

    def test_direct_debt_coupling_reverses_action_with_history(self):
        actions = []
        for left in (True, False):
            e, o = pause_at_probe(left)
            action = debt_priority(e, o)
            self.assertTrue(o.action_mask[action])
            actions.append(action)
        self.assertEqual(actions, [1, 2])

    def test_diagnostic_episode_repeat_and_denominator(self):
        s = history_scenario(True)
        c = load_model_config()
        first = run_episode(s, c, variant='B', selector=first_legal)
        second = run_episode(s, c, variant='B', selector=first_legal)
        self.assertEqual(normalized(first), normalized(second))
        self.assertEqual(first['metrics']['generated'], 5)
        self.assertEqual(first['proxy_packet_count'], 5)
        self.assertEqual(first['metrics']['on_time']+first['metrics']['not_on_time'], 5)

    def test_suite_is_separate_fixed_bounded_protocol_without_training(self):
        recipe = json.loads(CONFIG.read_text(encoding='utf-8'))
        cases = diagnostic_cases(recipe)
        self.assertEqual(len(cases), 24)
        self.assertFalse(recipe['retraining'])
        self.assertEqual(recipe['batches'], 32)
        self.assertEqual(len(recipe['definitions']), 8)
        self.assertTrue(all(len(s.packets) <= 96 for s, _, _, _ in cases))

    def test_frozen_inputs_and_checkpoints_preserved(self):
        self.assertTrue(capture()['G1_G7_verified'])


if __name__ == '__main__':
    unittest.main()
