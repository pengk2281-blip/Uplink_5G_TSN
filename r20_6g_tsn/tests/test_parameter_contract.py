"""Check malformed evidence, unit mistakes and premature migration readiness."""
import copy
import unittest
from r20_6g_tsn.parameters import load_study_profile, load_sources, validate_study
from r20_6g_tsn.check_migration import assess_readiness, load_profile, load_stage_status


class ParameterContractTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_study_profile()

    def change(self, name, value):
        self.profile['parameters'][name]['value'] = value
        return validate_study(self.profile)

    def assume_for_test(self, name, value):
        # Test fixtures are not experiment values and are never saved to config.
        item = self.profile['parameters'][name]
        item.update(value=value, status='selected', evidence_type='research_assumption',
                    source_id='STD_RAN1_050', version='0.5.0', clause='test fixture',
                    assumption_reason='Counterexample for schema validation only',
                    sensitivity_range='Not an experimental configuration')

    def test_known_sources_and_complete_baseline_pass(self):
        result = validate_study(self.profile)
        self.assertTrue(result['valid'], result['errors'])
        self.assertTrue(result['parameter_fields_complete'])
        self.assertEqual(result['pending_required'], [])

    def test_physical_slot_is_not_old_code_tick_or_cqf_cycle(self):
        result = self.change('physical_slot_ms', 0.125)
        self.assertIn('NR starting point: physical slot and SCS inconsistent', result['errors'])

    def test_rb_bandwidth_uses_scs_and_subcarrier_count(self):
        result = self.change('rb_occupied_bandwidth_mhz', 0.72)
        self.assertIn('RB occupied bandwidth inconsistent with SCS', result['errors'])

    def test_units_are_not_silently_converted(self):
        self.profile['parameters']['physical_slot_ms']['unit'] = 'us'
        self.assertTrue(any('expected unit ms' in x for x in validate_study(self.profile)['errors']))

    def test_nonfinite_negative_and_boolean_numbers_are_rejected(self):
        for value in (float('nan'), float('inf'), -0.5, True):
            with self.subTest(value=value):
                self.assertFalse(self.change('physical_slot_ms', value)['valid'])

    def test_literature_cqf_value_cannot_be_labelled_3gpp(self):
        self.profile['parameters']['cqf_cycle_ms']['evidence_type'] = 'standard_explicit'
        self.assertTrue(any('non-3GPP' in x for x in validate_study(self.profile)['errors']))

    def test_revision_and_hash_changes_are_rejected(self):
        self.profile['parameters']['physical_slot_ms']['version'] = '20.0.0'
        self.assertTrue(any('revision mismatch' in x for x in validate_study(self.profile)['errors']))
        sources = copy.deepcopy(load_sources())
        sources[0]['sha256'] = '0' * 64
        self.assertTrue(any('source version changed' in x for x in validate_study(load_study_profile(), sources)['errors']))

    def test_unknown_source_is_rejected(self):
        self.profile['parameters']['physical_slot_ms']['source_id'] = 'R20'
        self.assertTrue(any('unknown source_id' in x for x in validate_study(self.profile)['errors']))

    def test_research_assumption_requires_rationale_and_sensitivity(self):
        self.profile['parameters']['access_mechanism']['sensitivity_range'] = None
        self.assertTrue(any('assumption needs rationale' in x for x in validate_study(self.profile)['errors']))

    def test_required_gap_cannot_be_hidden_as_deferred(self):
        self.profile['parameters']['ack_delay_ms'].update(value=None, evidence_type='unknown', status='deferred_after_G2')
        self.assertTrue(any('cannot bypass gate' in x for x in validate_study(self.profile)['errors']))

    def test_arbitrary_populated_legacy_fields_cannot_enable_training(self):
        legacy = copy.deepcopy(load_profile())
        for section in ('wireless', 'tsn', 'traffic_and_observation'):
            for key in legacy[section]:
                legacy[section][key] = 0
        # Stage2's negative case assumes G5 is closed. Declare that premise
        # locally, so plain discovery never depends on the live gate lifecycle.
        stages = copy.deepcopy(load_stage_status())
        stages['gates']['G5']['status'] = 'blocked'
        result = assess_readiness(profile=legacy, stages=stages)
        self.assertFalse(result['ready_for_rl_adaptation'])
        self.assertFalse(result['ready_for_wireless_training'])

    def test_claimed_pass_without_test_evidence_cannot_enable_training(self):
        stages = copy.deepcopy(load_stage_status())
        for item in stages['gates'].values():
            item.update(status='passed', evidence_path='does_not_exist.json')
        result = assess_readiness(stages=stages)
        self.assertFalse(any(result['verified_gates'].values()))

    def test_missing_schema_record_is_an_error(self):
        del self.profile['parameters']['packet_size_bytes']
        self.assertFalse(validate_study(self.profile)['valid'])

    def test_rb_allocation_cannot_exceed_bandwidth(self):
        self.assume_for_test('available_rb_budget', 10)
        self.assume_for_test('bandwidth_mhz', 1)
        self.assertTrue(any('RB allocation exceeds bandwidth' in x for x in validate_study(self.profile)['errors']))

    def test_calendar_rejects_duplicate_and_out_of_budget_rbs(self):
        self.assume_for_test('available_rb_budget', 2)
        for rbs, message in [([0, 0], 'duplicate RB'), ([2], 'outside configured budget')]:
            self.assume_for_test('ul_resource_calendar', [dict(start_ms=0, end_ms=0.5, rb_indices=rbs, symbols=14)])
            with self.subTest(rbs=rbs):
                self.assertTrue(any(message in x for x in validate_study(self.profile)['errors']))

    def test_calendar_rejects_overlapping_same_rb(self):
        self.assume_for_test('available_rb_budget', 2)
        self.assume_for_test('ul_resource_calendar', [
            dict(start_ms=0, end_ms=0.25, rb_indices=[0], symbols=7),
            dict(start_ms=0.2, end_ms=0.4, rb_indices=[0], symbols=7)])
        self.assertIn('resource calendar has overlapping RB opportunities',
                      validate_study(self.profile)['errors'])

    def test_cqf_batch_cannot_exceed_buffer_or_link_capacity(self):
        for name, value in [('cqf_batch_capacity_packets', 3), ('cqf_buffer_capacity_packets', 2),
                            ('packet_size_bytes', 100), ('tsn_wire_overhead_bytes', 20), ('tsn_link_rate_mbps', 1)]:
            self.assume_for_test(name, value)
        errors = validate_study(self.profile)['errors']
        self.assertIn('CQF batch capacity exceeds buffer capacity', errors)
        self.assertIn('CQF batch data exceeds per-cycle link capacity', errors)

    def test_physical_branch_cannot_hide_missing_channel_parameters(self):
        self.assume_for_test('link_abstraction', 'physical_bler_table')
        result = validate_study(self.profile)
        self.assertIn('noise_figure_db', result['pending_required'])
        self.assertNotIn('noise_figure_db', result['deferred'])

    def test_stale_gate_hash_cannot_claim_model_boundary_pass(self):
        stages = copy.deepcopy(load_stage_status())
        stages['gates']['G1']['evidence_sha256'] = '0' * 64
        self.assertFalse(assess_readiness(stages=stages)['verified_gates']['G1'])

    def test_byte_counts_cannot_be_fractional(self):
        self.assume_for_test('l2_overhead_bytes', 1.5)
        self.assertTrue(any('value must be integer' in x for x in validate_study(self.profile)['errors']))

    def test_extended_cp_symbol_count_cannot_be_mixed_with_normal_cp(self):
        result = self.change('symbols_per_slot', 12)
        self.assertTrue(any('inconsistent symbols_per_slot' in x for x in result['errors']))


if __name__ == '__main__':
    unittest.main()
