"""Boundary checks for G2 calculations; fixture numbers are not study values."""
import copy
from decimal import Decimal
import unittest

from r20_6g_tsn.g2_models import (radio_capacity, failure_probability,
                                   retry_opportunity, cqf_capacity,
                                   cqf_cycle_service, cqf_earliest_completion)
from r20_6g_tsn.parameters import load_study_profile, validate_study


class G2ModelTests(unittest.TestCase):
    def radio(self, **overrides):
        args = dict(rbs=4, symbols=7, subcarriers_per_rb=12,
                    modulation_order=2, target_code_rate=0.5,
                    overhead_re_per_rb=12, tb_crc_bits=24,
                    l2_overhead_bytes=4, packet_size_bytes=20)
        args.update(overrides)
        return radio_capacity(**args)

    def test_radio_conversion_chain_and_packet_floor(self):
        result = self.radio()
        self.assertEqual((result.resource_elements, result.data_resource_elements,
                          result.coded_bits, result.information_bits,
                          result.payload_budget_bits, result.packets),
                         (336, 288, 576, 288, 264, 1))
        self.assertEqual(self.radio(rbs=8).packets, 2)

    def test_radio_overhead_and_payload_boundaries(self):
        self.assertEqual(self.radio(packet_size_bytes=33).packets, 0)
        with self.assertRaises(ValueError):
            self.radio(overhead_re_per_rb=84)
        with self.assertRaises(ValueError):
            self.radio(target_code_rate=1.01)
        with self.assertRaises(ValueError):
            self.radio(rbs=True)

    def test_failure_probability_and_correlation_contract(self):
        self.assertEqual(failure_probability(tb_per=0.1), Decimal('0.1'))
        self.assertEqual(failure_probability(tb_per=0.1, previous_failure=True,
                                             after_failure_per=0.5), Decimal('0.5'))
        for value in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                failure_probability(tb_per=value)
        with self.assertRaises(ValueError):
            failure_probability(tb_per=0.1, after_failure_per=0.5)

    def test_retry_waits_for_feedback_and_respects_deadline(self):
        args = dict(tx_end_ms=0.25, decode_delay_ms=0.05,
                    feedback_delay_ms=0.1,
                    opportunities=[(0.5, 0.75), (0.25, 0.5)],
                    attempt_number=1, max_attempts=2,
                    deadline_ms=1, post_radio_min_ms=0.1)
        self.assertEqual(retry_opportunity(**args), (Decimal('0.5'), Decimal('0.75')))
        self.assertIsNone(retry_opportunity(**(args | {'deadline_ms': 0.8})))
        self.assertIsNone(retry_opportunity(**(args | {'attempt_number': 2})))
        with self.assertRaises(ValueError):
            retry_opportunity(**(args | {'attempt_number': 3}))

    def test_cqf_link_buffer_gate_and_radio_arrivals(self):
        args = dict(link_rate_mbps=10, cycle_ms=0.125,
                    packet_size_bytes=36, l2_overhead_bytes=4,
                    buffer_packets=8, gate_limit_packets=8)
        self.assertEqual(cqf_capacity(**args), 3)
        self.assertEqual(cqf_capacity(**(args | {'buffer_packets': 2})), 2)
        self.assertEqual(cqf_capacity(**(args | {'gate_limit_packets': 1})), 1)
        state = cqf_cycle_service(**(args | {'buffer_packets': 4}),
                                  radio_arrivals=5, queued_packets=1)
        self.assertEqual(state, {'admitted': 3, 'dropped': 2,
                                 'served': 3, 'remaining': 1})

    def test_cqf_boundary_and_retry_deadline(self):
        path = dict(cycle_ms=0.125, phase_ms=0, hops=1,
                    interhop_delay_ms=0)
        self.assertEqual(cqf_earliest_completion(entry_ms=0.25, **path),
                         Decimal('0.500'))
        self.assertEqual(cqf_earliest_completion(entry_ms=0.249, **path),
                         Decimal('0.375'))
        args = dict(tx_end_ms=0.25, decode_delay_ms=0.05,
                    feedback_delay_ms=0.1,
                    opportunities=[(0.5, 0.75)], attempt_number=1,
                    max_attempts=2, post_radio_min_ms=0.05, cqf_path=path)
        self.assertIsNone(retry_opportunity(**(args | {'deadline_ms': 0.9})))
        self.assertEqual(retry_opportunity(**(args | {'deadline_ms': 1.0})),
                         (Decimal('0.5'), Decimal('0.75')))

    def test_removed_required_values_remain_blocking(self):
        profile = load_study_profile()
        for name in ('tb_error_probability', 'overhead_re_per_rb'):
            profile['parameters'][name].update(value=None, evidence_type='unknown', status='pending')
        result = validate_study(profile)
        self.assertTrue(result['valid'], result['errors'])
        self.assertIn('tb_error_probability', result['pending_required'])
        self.assertIn('overhead_re_per_rb', result['pending_required'])
        self.assertFalse(result['parameter_fields_complete'])

    def test_profile_probability_and_rate_ranges(self):
        for name, value in [('target_code_rate', 1.2),
                            ('tb_error_probability', -0.01)]:
            profile = copy.deepcopy(load_study_profile())
            item = profile['parameters'][name]
            item.update(value=value, evidence_type='research_assumption',
                        source_id='STD_RAN1_050', version='0.5.0',
                        clause='test fixture', assumption_reason='range counterexample',
                        sensitivity_range='fixture only', status='selected')
            self.assertFalse(validate_study(profile)['valid'])

    def test_profile_rejects_calendar_with_no_packet_capacity(self):
        profile = load_study_profile()
        values = dict(available_rb_budget=1, bandwidth_mhz=1,
                      transmission_symbols=7,
                      ul_resource_calendar=[dict(start_ms=0, end_ms=0.25,
                                                 rb_indices=[0], symbols=7)],
                      modulation_order=2, target_code_rate=1,
                      overhead_re_per_rb=0, tb_crc_bits=0,
                      l2_overhead_bytes=0, packet_size_bytes=100)
        for name, value in values.items():
            profile['parameters'][name].update(
                value=value, evidence_type='research_assumption',
                source_id='STD_RAN1_050', version='0.5.0',
                clause='test fixture', assumption_reason='capacity counterexample',
                sensitivity_range='fixture only', status='selected')
        self.assertIn('no radio opportunity can carry one configured packet',
                      validate_study(profile)['errors'])


if __name__ == '__main__':
    unittest.main()
