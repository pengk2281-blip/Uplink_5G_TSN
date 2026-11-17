"""Deadline equal/one tick late, drain and all-generated denominator."""
from dataclasses import replace
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.event_engine import Simulator, EventType as E
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.evaluation.metrics import meets_deadline


class DeadlineMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=load_model_config()

    def test_deadline_equal_one_tick_before_after_and_missing(self):
        self.assertTrue(meets_deadline(30719,30720))
        self.assertTrue(meets_deadline(30720,30720))
        self.assertFalse(meets_deadline(30721,30720))
        self.assertFalse(meets_deadline(None,30720))

    def test_same_tick_delivery_precedes_deadline_check(self):
        sim=Simulator(self.config,{'p':(False,True)})
        sim.add_trace([PacketSpec('p',0,30720)]);sim.run()
        at=[e['event'] for e in sim.log if e['tick']==30720]
        self.assertLess(at.index(E.DELIVERED.value),at.index(E.DEADLINE_CHECK.value))
        self.assertNotIn(E.DEADLINE_MISS.value,at)

    def test_inflight_packet_can_be_delivered_one_tick_late(self):
        # Diagnostic phase perturbation, not a changed frozen study profile.
        cfg=replace(self.config,cqf_phase_ticks=1)
        sim=Simulator(cfg)
        sim.add_gateway_trace([PacketSpec('p',0,30720)],{'p':26880})
        stats=sim.run()
        p=sim.packets['p']
        self.assertEqual(p.delivery_tick,30721)
        self.assertTrue(p.delivered);self.assertFalse(p.on_time)
        self.assertEqual((stats['generated'],stats['late_delivered'],stats['on_time']),(1,1,0))

    def test_boundary_late_final_delivery_does_not_become_on_time(self):
        sim=Simulator(self.config)
        sim.add_gateway_trace([PacketSpec('p',0,30720)],{'p':26880})
        stats=sim.run()
        self.assertEqual(stats['delivered'],1)
        self.assertEqual(stats['on_time'],0)
        self.assertEqual(sim.packets['p'].failure_reason,'late_delivery')

    def test_double_failed_packet_remains_in_denominator(self):
        sim=Simulator(self.config,{'a':(True,), 'b':(False,False)})
        sim.add_trace([PacketSpec('a',0,30720),PacketSpec('b',122880,30720)])
        stats=sim.run()
        self.assertEqual(stats['on_time_fraction'],[1,2])
        self.assertEqual(stats['denominator_packet_ids'],['a','b'])
        self.assertEqual(stats['undelivered'],1)

    def test_cutoff_keeps_pending_generated_packet_and_resume(self):
        sim=Simulator(self.config,{'p':(False,True)})
        sim.add_trace([PacketSpec('p',0,30720)])
        early=sim.run(until_tick=10000)
        self.assertEqual(early['generated'],1)
        self.assertEqual(early['on_time_fraction'],[0,1])
        self.assertFalse(early['finalized'])
        final=sim.run()
        self.assertTrue(final['finalized'])
        self.assertEqual(final['on_time_fraction'],[1,1])

    def test_no_generation_yet_not_counted_as_generated(self):
        sim=Simulator(self.config,{'p':(True,)})
        sim.add_trace([PacketSpec('p',122880,30720)])
        early=sim.run(until_tick=0)
        self.assertEqual(early['generated'],0)
        self.assertEqual(early['on_time_fraction'],[0,0])

    def test_empty_trace_and_duplicate_deliveries_do_not_inflate_counts(self):
        sim=Simulator(self.config)
        self.assertEqual(sim.run()['generated'],0)
        sim=Simulator(self.config,{'p':(True,)})
        sim.add_trace([PacketSpec('p',0,30720)])
        sim.queue.schedule(19201,E.DELIVERED,'p')
        stats=sim.run()
        self.assertEqual(stats['delivered_payload_bits'],160)
        self.assertEqual(stats['resource_prb_symbols'],24)


if __name__ == '__main__':
    unittest.main()
