"""Counterexamples to source laundering, nonuniform timing and retry metrics."""
import copy
import unittest

from r20_6g_tsn.parameters import load_study_profile, validate_study
from r20_6g_tsn.validate_g2_readiness import assess_g2_inputs
from r20_6g_tsn.verification.stage3_independent import compute


class ReclosureTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_study_profile()

    def value(self, name, value):
        self.profile['parameters'][name]['value'] = value

    def rejects(self, word):
        result = assess_g2_inputs(self.profile)
        self.assertFalse(result['profile_ready'], result)
        self.assertTrue(any(word in x for x in result['errors']), result['errors'])

    def test_relabelling_short_preparation_as_assumption_cannot_bypass_bound(self):
        self.value('ue_preparation_ms', 6028 / 30720)
        self.assertEqual(self.profile['parameters']['ue_preparation_ms']['evidence_type'], 'research_assumption')
        self.rejects('source condition')

    def test_explicit_nr_bound_and_application_latency_are_separate(self):
        self.profile['parameters']['ue_preparation_ms']['evidence_type'] = 'standard_derived'
        self.profile['parameters']['ue_preparation_ms'].update(source_id='STD_NR_38214_1640', version='16.4.0')
        self.rejects('research reuse')

    def test_wrong_d21_dmrs_only_claim_is_rejected(self):
        self.value('first_pusch_symbol_mode', 'dmrs_only')
        self.rejects('first-symbol')

    def test_wrong_derived_bound_is_rejected(self):
        self.value('nr_preparation_bound_ms', 6028 / 30720)
        self.rejects('derived bound')

    def test_type2_must_be_enabled(self):
        self.profile['parameters']['nr_reuse_conditions']['value']['processing_type2_enabled'] = False
        self.rejects('processingType2Enabled')

    def test_extra_delay_conditions_cannot_silently_reuse_fast_bound(self):
        original = copy.deepcopy(self.profile)
        for key, value in [('bwp_switch', True), ('timing_advance_ticks', 1), ('dl_scs_khz', 15), ('pucch_overlap', True)]:
            with self.subTest(key=key):
                self.profile = copy.deepcopy(original)
                self.profile['parameters']['nr_reuse_conditions']['value'][key] = value
                self.rejects('NR source conditions')

    def test_conditions_are_typed_and_complete(self):
        self.profile['parameters']['nr_reuse_conditions']['value']['layers'] = True
        self.assertFalse(validate_study(self.profile)['valid'])
        self.profile = load_study_profile()
        del self.profile['parameters']['nr_reuse_conditions']['value']['pucch_overlap']
        self.assertFalse(validate_study(self.profile)['valid'])

    def test_mapping_a_cannot_inherit_nonzero_short_mapping_b_windows(self):
        self.value('pusch_mapping_type', 'A')
        self.rejects('mapping/DMRS')

    def test_nonuniform_calendar_cannot_claim_uniform_half_ms_gaps(self):
        self.value('calendar_spacing_model', 'uniform')
        self.rejects('scheduling interval')

    def test_same_ue_overlapping_grants_rejected_even_with_disjoint_rbs(self):
        self.value('available_rb_budget', 24)
        windows = self.profile['parameters']['ul_resource_calendar']['value']
        windows[1].update(start_ms=windows[0]['start_ms'], end_ms=windows[0]['end_ms'], rb_indices=list(range(12, 24)))
        self.rejects('same UE')

    def test_eleven_prbs_fail_declared_quarter_headroom_criterion(self):
        self.value('available_rb_budget', 11)
        for window in self.profile['parameters']['ul_resource_calendar']['value']:
            window['rb_indices'] = list(range(11))
        self.rejects('headroom')

    def test_single_attempt_has_p_loss_not_p_squared_and_no_retry_certificate(self):
        self.value('max_attempts', 1)
        result = assess_g2_inputs(self.profile)
        self.assertTrue(result['profile_ready'], result['errors'])
        self.assertEqual(len(result['paths']), 1)
        self.assertEqual(result['failures']['on_time_delivery_probability_under_iid'], 0.9)
        self.assertEqual(result['failures']['all_attempts_fail_probability_under_iid'], 0.1)
        self.assertEqual(result['failures']['max_retries'], 0)

    def test_probability_is_variable_without_relabelling_it_as_ul_standard(self):
        self.value('tb_error_probability', 0.2)
        result = assess_g2_inputs(self.profile)
        self.assertTrue(result['profile_ready'], result['errors'])
        self.assertEqual(result['failures']['on_time_delivery_probability_under_iid'], 0.96)
        self.profile['parameters']['tb_error_probability'].update(evidence_type='standard_explicit', source_id='STD_NR_38214_1640', version='16.4.0')
        self.rejects('research assumption')

    def test_unsupported_one_point_five_ms_cannot_become_business_deadline(self):
        self.value('baseline_deadline_ms', 1.5)
        self.rejects('registered application')

    def test_new_cqf_boundary_tolerates_1199_ticks_but_not_1200(self):
        self.value('forwarding_delay_ms', (1536 + 1199) / 30720)
        result = assess_g2_inputs(self.profile)
        self.assertTrue(result['profile_ready'], result['errors'])
        self.assertEqual(result['paths'][1]['cqf_entry_margin_ticks'], 1)
        self.value('forwarding_delay_ms', (1536 + 1200) / 30720)
        self.rejects('retry')

    def test_independent_current_profile_uses_exact_ticks_and_all_five_cases(self):
        from pathlib import Path
        result = compute(Path(__file__).resolve().parents[1] / 'configs/study_profile.json')
        self.assertTrue(result['G3_mathematical_acceptance'], result['checks'])
        self.assertEqual(result['first_success']['total_ms'] * 30720, 19200)
        self.assertEqual(result['one_retry']['total_ms'] * 30720, 30720)
        self.assertEqual(result['standard_applicability']['d21'], 1)
        self.assertEqual(len(result['groups']), 5)
        self.assertTrue(all(group['passed'] for group in result['groups']))


if __name__ == '__main__':
    unittest.main()
