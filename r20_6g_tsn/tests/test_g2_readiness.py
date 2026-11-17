"""Current V2 joint budget, boundaries and regressions for the G3 source error.

Tests use the current typed source conditions. Relabelling an invalid 6028-tick
budget as a research assumption cannot bypass the capability constraint.
"""
import unittest

from r20_6g_tsn.parameters import load_study_profile as load_current_profile, validate_study
from r20_6g_tsn.validate_g2_readiness import assess_g2_inputs


def load_study_profile():
    return load_current_profile()


class G2ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_study_profile()

    def set_value(self, key, value):
        self.profile['parameters'][key]['value'] = value

    def blocked(self, message=None):
        result = assess_g2_inputs(self.profile)
        self.assertFalse(result['profile_ready'], result)
        self.assertTrue(result['errors'])
        if message:
            self.assertTrue(any(message in e for e in result['errors']), result['errors'])

    def test_complete_first_and_retry_paths_in_integer_ticks(self):
        result = assess_g2_inputs(self.profile)
        self.assertTrue(result['profile_ready'], result['errors'])
        first, retry = result['paths']
        self.assertEqual(first['total_ticks'], 19200)
        self.assertEqual(retry['total_ticks'], 30720)
        self.assertEqual([p['total_ms'] for p in result['paths']], [0.625, 1.0])
        self.assertEqual(first['initial_preparation_ticks'], 7124)
        self.assertEqual(first['attempts'][0]['tx_start_ticks'], 7688)
        self.assertEqual(retry['attempts'][1]['tx_start_ticks'], 20856)
        self.assertEqual(retry['gateway_entry_ticks'], 25680)
        self.assertEqual(retry['cqf_service_start_ticks'], 26880)
        self.assertEqual(retry['deadline_slack_ticks'], 0)
        self.assertEqual(retry['cqf_entry_margin_ticks'], 1200)

    def test_success_forwarding_does_not_wait_for_ue_ack(self):
        first = assess_g2_inputs(self.profile)['paths'][0]
        self.assertLess(first['gateway_entry_ticks'], first['attempts'][0]['feedback_ready_ticks'])

    def test_retry_waits_for_feedback_and_ue_preparation(self):
        attempts = assess_g2_inputs(self.profile)['paths'][1]['attempts']
        self.assertEqual(attempts[0]['feedback_ready_ticks'], 13168)
        self.assertGreaterEqual(attempts[1]['tx_start_ticks'], 13168 + 7124)
        self.set_value('ue_preparation_ms', 12 * 1096 / 30720)
        self.blocked('retry')

    def test_cqf_capacity_and_rates_use_seconds_and_wire_overhead(self):
        c = assess_g2_inputs(self.profile)['capacity']
        self.assertEqual(c['wire_bits_per_packet'], 84 * 8)
        self.assertEqual(c['physical_cqf_packets_per_cycle'], 18)
        self.assertEqual(c['configured_cqf_packets_per_cycle'], 1)
        self.assertEqual(c['radio_max_packets_per_second'], 2000)
        self.assertEqual(c['cqf_packets_per_second'], 8000)
        self.assertEqual(c['business_packets_per_second'], 250)
        self.assertEqual(c['worst_case_required_attempts_per_second'], 500)

    def test_twelve_prbs_have_headroom_and_eight_cannot_carry_packet(self):
        radio = assess_g2_inputs(self.profile)['radio_capacity'][0]
        self.assertEqual((radio['resource_elements'], radio['data_resource_elements'],
                          radio['coded_bits'], radio['information_bits'],
                          radio['payload_budget_bits'], radio['packets']),
                         (288, 216, 864, 366, 350, 1))
        self.set_value('available_rb_budget', 8)
        for window in self.profile['parameters']['ul_resource_calendar']['value']:
            window['rb_indices'] = list(range(8))
        self.blocked('carry one')

    def test_cqf_exact_boundary_cannot_be_admitted_in_frozen_batch(self):
        # At exactly .875 ms the retry packet misses that frozen batch.
        self.set_value('forwarding_delay_ms', (1536 + 1200) / 30720)
        self.blocked('retry')

    def test_one_tick_before_cqf_boundary_remains_legal(self):
        self.set_value('forwarding_delay_ms', (1536 + 1199) / 30720)
        result = assess_g2_inputs(self.profile)
        self.assertTrue(result['profile_ready'], result['errors'])
        self.assertEqual(result['paths'][1]['cqf_entry_margin_ticks'], 1)

    def test_decode_and_feedback_increases_must_fit_reserved_dl_symbols(self):
        for name, value in [('decode_delay_ms', 2192 / 30720), ('ack_delay_ms', 3288 / 30720)]:
            with self.subTest(name=name):
                self.profile = load_study_profile()
                self.set_value(name, value)
                self.blocked('reserved DL')

    def test_third_attempt_cannot_pass_deadline(self):
        self.set_value('max_attempts', 3)
        self.blocked('retry')

    def test_negative_or_fractional_attempt_limit_is_illegal(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value):
                self.set_value('max_attempts', value)
                self.blocked()

    def test_failure_is_reported_as_loss_without_delivery_time(self):
        f = assess_g2_inputs(self.profile)['failures']
        self.assertEqual(f['max_retries'], 1)
        self.assertEqual(f['all_attempts_fail_probability_under_iid'], 0.01)
        self.assertEqual(f['all_fail_terminal_feedback_ticks'], 26336)
        self.assertIsNone(f['delivery_time_for_all_fail'])
        self.set_value('tb_error_probability', 1)
        self.blocked('no possible delivered path')

    def test_missing_primary_parameter_cannot_be_deferred(self):
        self.profile['parameters']['ack_delay_ms'].update(
            value=None, status='deferred_after_G2', evidence_type='unknown')
        self.blocked('cannot bypass')

    def test_deferred_optional_physical_and_rl_inputs_do_not_block(self):
        result = validate_study(self.profile)
        self.assertTrue(result['parameter_fields_complete'])
        self.assertEqual(len(result['deferred']), 11)
        self.assertIn('rl_interface', result['deferred'])
        self.assertIn('noise_figure_db', result['deferred'])

    def test_equal_symbol_duration_approximation_is_rejected(self):
        self.set_value('symbol_lengths_ticks', [15360 / 14] * 14)
        self.blocked()

    def test_wrong_tdd_direction_and_schedule_interval_are_rejected(self):
        self.set_value('tdd_symbol_directions', 'GGGGGGDDGDDGGG')
        self.blocked('direction')
        self.profile = load_study_profile()
        self.set_value('scheduling_interval_ms', 1)
        self.blocked('scheduling interval')

    def test_large_payload_low_link_rate_and_empty_buffer_fail(self):
        for key, value in [('packet_size_bytes', 100), ('tsn_link_rate_mbps', 1),
                           ('cqf_buffer_capacity_packets', 0)]:
            with self.subTest(key=key):
                self.profile = load_study_profile()
                self.set_value(key, value)
                self.blocked()

    def test_phase_shift_and_shorter_deadline_do_not_inherit_fixed_proof(self):
        self.set_value('traffic_phases_ms', [1000 / 30720])
        self.blocked('retry')
        self.profile = load_study_profile()
        self.set_value('baseline_deadline_ms', 0.9)
        self.blocked('active G2 deadline')

    def test_mcs_tuple_must_match_selected_row(self):
        self.set_value('target_code_rate', 0.5)
        self.blocked('MCS12')

    def test_perfect_observation_never_authorizes_future_state(self):
        self.set_value('downstream_observation_policy', 'oracle_future_state')
        self.blocked('hidden/future')

    def test_old_symbol6_calendar_with_correct_preparation_still_blocks_retry(self):
        profile = load_current_profile()
        profile['parameters']['ul_resource_calendar']['value'] = [
            dict(start_ms=a / 30720, end_ms=b / 30720, rb_indices=list(range(12)), symbols=2)
            for a, b in [(6592, 8784), (21952, 24144)]]
        profile['parameters']['tdd_symbol_directions']['value'] = 'GGGGGGUUGDDGGG'
        result = assess_g2_inputs(profile)
        self.assertFalse(result['profile_ready'])
        self.assertTrue(any('retry' in error for error in result['errors']), result['errors'])

    def test_invalid_nr_d21_condition_cannot_return_as_standard_derivation(self):
        profile = load_current_profile()
        profile['parameters']['ue_preparation_ms']['value'] = 6028 / 30720
        result = assess_g2_inputs(profile)
        self.assertFalse(result['profile_ready'])
        self.assertTrue(any('source condition' in error for error in result['errors']), result['errors'])


if __name__ == '__main__':
    unittest.main()
