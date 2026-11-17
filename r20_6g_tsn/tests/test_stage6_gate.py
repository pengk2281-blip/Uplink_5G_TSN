"""Live optional-runtime bindings cannot be replaced by checkpoint labels."""
import unittest
import copy
from rl_training.train_ppo import bindings
from r20_6g_tsn.verification.validate_stage6 import optional_runtime_integrity
from r20_6g_tsn.check_migration import assess_readiness, load_profile, load_stage_status


class RuntimeBindingTests(unittest.TestCase):
    def test_live_numerical_runtime_sources_bound(self):
        checks = optional_runtime_integrity(bindings()['runtime_source_hashes'])
        self.assertEqual(len(checks), 4)
        self.assertTrue(all(checks.values()))

    def test_changed_digest_or_path_outside_repository_rejected(self):
        self.assertFalse(all(optional_runtime_integrity({'rl_training/ppo_runtime.py': '0'*64}).values()))
        self.assertFalse(all(optional_runtime_integrity({'../unrelated.py': '0'*64}).values()))

    @staticmethod
    def zero_tracking_view():
        view = copy.deepcopy(load_profile())
        for section in ('wireless', 'tsn', 'traffic_and_observation'):
            for key in view[section]: view[section][key] = 0
        return view

    def test_open_G5_legacy_tracking_mutation_does_not_change_real_readiness(self):
        canonical = assess_readiness()
        mutated = assess_readiness(profile=self.zero_tracking_view())
        self.assertTrue(all(canonical['verified_gates'][f'G{i}'] for i in range(1,6)))
        self.assertTrue(canonical['ready_for_rl_adaptation'])
        for key in ('ready_for_rl_adaptation', 'ready_for_wireless_training', 'verified_gates', 'study_parameter_check'):
            self.assertEqual(canonical[key], mutated[key])

    def test_closed_G5_zero_tracking_cannot_enable_readiness(self):
        stages = copy.deepcopy(load_stage_status()); stages['gates']['G5']['status'] = 'blocked'
        for view in (load_profile(), self.zero_tracking_view()):
            result = assess_readiness(profile=view, stages=stages)
            self.assertFalse(result['ready_for_rl_adaptation'])
            self.assertFalse(result['ready_for_wireless_training'])
