"""Guard provenance, independent imports and incomplete-model training gates."""
import copy
import unittest
from r20_6g_tsn.check_migration import load_profile, unresolved_fields, validate


class PreparationBoundaryTests(unittest.TestCase):
    def test_registered_evidence_and_independent_definitions(self):
        self.assertEqual(validate(load_profile()), [])

    def test_changed_source_revision_is_detected(self):
        profile = copy.deepcopy(load_profile())
        profile['source_files'][0]['sha256'] = '0' * 64
        self.assertTrue(any('source version changed' in error for error in validate(profile)))

    def test_model_is_not_ready_until_time_and_wireless_definitions_exist(self):
        pending = unresolved_fields(load_profile())
        self.assertIn('wireless.scheduling_interval_ms', pending)
        self.assertIn('wireless.access_mechanism', pending)
        self.assertIn('tsn.cqf_cycle_ms', pending)


if __name__ == '__main__':
    unittest.main()
