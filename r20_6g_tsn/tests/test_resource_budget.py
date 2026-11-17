"""Physical resource invariants, with direct conflict counterexamples."""
from dataclasses import replace
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.event_engine import Simulator
from r20_6g_tsn.model.resources import Opportunity, ResourceBook
from r20_6g_tsn.model.traffic import PacketSpec


class ResourceBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config()

    def op(self, **kwargs):
        return replace(Opportunity('x', 7688, 9880, tuple(range(12)), 2, 350), **kwargs)

    def test_single_PDU_fits_but_two_do_not(self):
        b = ResourceBook(); op = self.op()
        self.assertIsNone(b.admit(op, 'a', 'ue0', 256))
        b = ResourceBook()
        self.assertEqual(b.admit(op, 'a+b', 'ue0', 512), 'radio_capacity_insufficient')
        self.assertEqual(len(b.reservations), 0)

    def test_distinct_UE_shared_RBs_conflict(self):
        b = ResourceBook(); op = self.op()
        b.admit(op, 'a', 'ue0', 256)
        self.assertEqual(b.admit(op, 'b', 'ue1', 256), 'shared_RB_overlap')

    def test_same_UE_disjoint_RBs_still_conflict(self):
        b = ResourceBook(); op = self.op()
        b.admit(op, 'a', 'ue0', 256)
        other = self.op(opportunity_id='y', rb_indices=tuple(range(12, 24)))
        self.assertEqual(b.admit(other, 'b', 'ue0', 256), 'same_UE_overlap')

    def test_distinct_UE_disjoint_RBs_are_not_false_conflicts(self):
        b = ResourceBook(); b.admit(self.op(), 'a', 'ue0', 256)
        self.assertIsNone(b.admit(self.op(rb_indices=tuple(range(12,24))), 'b', 'ue1', 256))

    def test_half_open_abutting_intervals_release_resource(self):
        b = ResourceBook(); b.admit(self.op(), 'a', 'ue0', 256)
        self.assertIsNone(b.admit(self.op(start_tick=9880, end_tick=12072), 'b', 'ue0', 256))

    def test_capacity_exact_boundary_and_one_bit_over(self):
        self.assertIsNone(ResourceBook().admit(self.op(), 'a', 'ue0', 350))
        self.assertEqual(ResourceBook().admit(self.op(), 'a', 'ue0', 351), 'radio_capacity_insufficient')

    def test_two_ready_packets_use_two_opportunities(self):
        sim = Simulator(self.config, {'a': (True,), 'b': (True,)})
        sim.add_trace([PacketSpec('a', 0, 30720), PacketSpec('b', 0, 30720)])
        stats = sim.run()
        self.assertEqual([sim.packets[p].first_tx_tick for p in ['a','b']], [7688, 20856])
        self.assertEqual([sim.packets[p].delivery_tick for p in ['a','b']], [19200, 30720])
        self.assertEqual(stats['radio_attempts'], 2)
        self.assertEqual(stats['resource_prb_symbols'], 48)
        self.assertTrue(any(e['event'] == 'resource_rejected' and e['packet_id'] == 'b' and e['tick'] == 7688 for e in sim.log))
        self.assertEqual(len(sim.resources.reservations), 2)

    def test_different_UE_conflict_in_actual_simulator(self):
        sim = Simulator(self.config, {'a': (True,), 'b': (True,)})
        sim.add_trace([PacketSpec('a',0,30720,ue_id='ue0'), PacketSpec('b',0,30720,ue_id='ue1')])
        sim.run()
        reasons = [e['detail'].get('reason') for e in sim.log if e['event'] == 'resource_rejected']
        self.assertIn('shared_RB_overlap', reasons)

    def test_insufficient_capacity_never_consumes_an_outcome(self):
        sim = Simulator(self.config, {'large': (True,)})
        sim.add_trace([PacketSpec('large', 0, 30720, payload_bytes=32)])
        stats = sim.run()
        self.assertEqual(stats['generated'], 1)
        self.assertEqual(stats['delivered'], 0)
        self.assertEqual(sim.packets['large'].failure_reason, 'radio_capacity_insufficient')
        self.assertEqual(len(sim.resources.reservations), 0)
        self.assertEqual(sim.outcomes.consumed, {})

    def test_malformed_resources_fail_early(self):
        for kwargs in [{'start_tick': 0.0}, {'rb_indices': (0,0)}, {'end_tick':7688}, {'symbols':True}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.op(**kwargs)


if __name__ == '__main__':
    unittest.main()
