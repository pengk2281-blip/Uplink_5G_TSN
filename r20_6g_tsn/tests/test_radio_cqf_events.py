"""Compare actual radio and CQF events to independently frozen hand values."""
from dataclasses import replace
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.cqf_service import CQFService
from r20_6g_tsn.model.event_engine import Simulator, EventType as E
from r20_6g_tsn.model.radio_service import DeterministicOutcomes
from r20_6g_tsn.model.traffic import PacketSpec, periodic_trace, State


class RadioCQFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config()

    def radio(self, seq):
        sim = Simulator(self.config, {'p': seq})
        sim.add_trace([PacketSpec('p',0,30720)])
        sim.run(); return sim

    def test_first_success_exact_events_and_ACK_does_not_block(self):
        sim = self.radio((True,)); p = sim.packets['p']; a=p.attempts[0]
        self.assertEqual((a.tx_start_tick,a.tx_end_tick,a.decode_tick,a.feedback_tick), (7688,9880,10976,13168))
        self.assertEqual((p.cqf_enqueue_tick,p.cqf_service_tick,p.delivery_tick), (12512,15360,19200))
        self.assertLess(p.cqf_enqueue_tick, a.feedback_tick)
        self.assertTrue(p.on_time)

    def test_failed_first_feedback_and_fresh_preparation_before_retry(self):
        sim=self.radio((False,True)); p=sim.packets['p']
        self.assertEqual((p.retransmission_tick,p.cqf_enqueue_tick,p.cqf_service_tick,p.delivery_tick), (20856,25680,26880,30720))
        self.assertEqual(p.attempts[1].decode_tick,24144)
        self.assertEqual(p.attempts[1].feedback_tick,26336)
        events=[(e['tick'],e['event']) for e in sim.log if e['packet_id']=='p']
        self.assertIn((13168,E.RETRY_PREP.value),events)
        self.assertIn((20292,E.PREP_COMPLETE.value),events)
        self.assertGreaterEqual(p.retransmission_tick,p.attempts[0].feedback_tick+7124)

    def test_double_failure_no_third_attempt_and_no_delivery(self):
        sim=self.radio((False,False)); p=sim.packets['p']
        self.assertEqual(p.attempt_count,2)
        self.assertFalse(p.delivered)
        self.assertIsNone(p.delivery_tick)
        self.assertEqual(p.current_state,State.UNDELIVERED)
        self.assertEqual(p.failure_reason,'all_attempts_failed')
        self.assertEqual([e['tick'] for e in sim.log if e['event']==E.UNDELIVERED.value],[26336])

    def test_outcome_not_observed_before_decode(self):
        sim=Simulator(self.config,{'p':(False,True)})
        sim.add_trace([PacketSpec('p',0,30720)])
        sim.run(until_tick=10975)
        self.assertEqual(sim.outcomes.consumed,{})
        self.assertIsNone(sim.packets['p'].attempts[0].success)
        sim.run(until_tick=10976)
        self.assertEqual(sim.outcomes.consumed,{'p':1})
        self.assertEqual(sim.packets['p'].current_state,State.WAIT_FEEDBACK)

    def test_invalid_or_missing_replay_never_defaults_to_success(self):
        for seq in [(), ('success',), (1,)]:
            with self.subTest(seq=seq),self.assertRaises(ValueError):
                DeterministicOutcomes({'p':seq})
        with self.assertRaises(ValueError):
            Simulator(self.config).add_trace([PacketSpec('p',0,30720)])
        with self.assertRaises(ValueError):
            self.radio((False,))

    def test_no_retry_when_known_full_path_would_miss_deadline(self):
        sim=Simulator(self.config,{'p':(False,True)})
        sim.add_trace([PacketSpec('p',0,30719)])
        stats=sim.run()
        self.assertEqual(sim.packets['p'].attempt_count,1)
        self.assertEqual(sim.outcomes.consumed,{'p':1})
        self.assertEqual(stats['on_time'],0)

    def test_CQF_one_tick_before_equal_and_after(self):
        for entry,service,delivery in [(26879,26880,30720),(26880,30720,34560),(26881,30720,34560)]:
            with self.subTest(entry=entry):
                sim=Simulator(self.config)
                sim.add_gateway_trace([PacketSpec('p',0,30720)],{'p':entry})
                sim.run();p=sim.packets['p']
                self.assertEqual((p.cqf_enqueue_tick,p.cqf_service_tick,p.delivery_tick),(entry,service,delivery))
                self.assertEqual(p.on_time,entry==26879)
                self.assertEqual(p.deadline_missed,entry!=26879)

    def test_CQF_1199_extra_ticks_fit_1200_crosses_boundary(self):
        for delay,expected in [(1199,30720),(1200,34560)]:
            with self.subTest(delay=delay):
                sim=Simulator(self.config)
                sim.add_gateway_trace([PacketSpec('p',0,30720)],{'p':25680+delay})
                sim.run();self.assertEqual(sim.packets['p'].delivery_tick,expected)

    def test_CQF_same_batch_overflow_preserves_failed_packet(self):
        sim=Simulator(self.config)
        sim.add_gateway_trace([PacketSpec('a',0,30720),PacketSpec('b',0,30720)],{'a':12512,'b':12512})
        stats=sim.run()
        self.assertEqual((stats['generated'],stats['delivered'],stats['undelivered']),(2,1,1))
        self.assertEqual(sim.packets['b'].failure_reason,'cqf_buffer_overflow')
        self.assertEqual(sim.cqf.peak_buffer_packets,1)

    def test_rotating_buffers_collect_while_previous_batch_serves(self):
        sim=Simulator(self.config)
        sim.add_gateway_trace([PacketSpec('a',0,30720),PacketSpec('b',0,30720)],{'a':12512,'b':15360})
        stats=sim.run()
        self.assertEqual(stats['delivered'],2)
        self.assertEqual([sim.packets[p].delivery_tick for p in ['a','b']],[19200,23040])

    def test_completion_releases_buffer_before_same_tick_arrival(self):
        sim=Simulator(self.config)
        sim.add_gateway_trace([PacketSpec('a',0,30720),PacketSpec('b',0,30720)],{'a':12512,'b':19200})
        sim.run()
        self.assertEqual(sim.packets['b'].delivery_tick,26880)
        self.assertEqual(sim.cqf.active,{})

    def test_CQF_link_bits_guard_even_when_buffer_is_empty(self):
        cqf=CQFService(self.config)
        self.assertEqual(self.config.cqf_cycle_bits,12500)
        self.assertEqual(cqf.enqueue('too_large',1,12501),{'rejected':'cqf_link_capacity_insufficient'})
        self.assertEqual(cqf.peak_buffer_packets,0)

    def test_duplicate_gateway_and_ACK_do_not_create_second_delivery(self):
        sim=Simulator(self.config,{'p':(True,)})
        sim.add_trace([PacketSpec('p',0,30720)])
        sim.queue.schedule(12513,E.FORWARD_COMPLETE,'p')
        sim.queue.schedule(13169,E.FEEDBACK,'p',attempt=1,success=True)
        sim.queue.schedule(19201,E.DELIVERED,'p')
        stats=sim.run()
        self.assertEqual(stats['delivered'],1)
        self.assertEqual(sim.packets['p'].delivery_tick,19200)
        self.assertEqual(len(sim.cqf.accepted_ids),1)
        self.assertEqual(sum(e['detail'].get('ignored')=='duplicate_delivery' for e in sim.log),1)

    def test_periodic_trace_drains_inflight_tail(self):
        trace=periodic_trace(self.config,2)
        sim=Simulator(self.config,{s.packet_id:(False,True) for s in trace})
        sim.add_trace(trace);stats=sim.run()
        self.assertEqual([s.generation_tick for s in trace],[0,122880])
        self.assertEqual([p.delivery_tick for p in sim.packets.values()],[30720,153600])
        self.assertEqual(stats['on_time_fraction'],[2,2])


if __name__ == '__main__':
    unittest.main()
