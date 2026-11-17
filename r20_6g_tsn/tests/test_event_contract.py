"""G4 causal event ordering, integer boundary conversion and packet histories."""
from dataclasses import replace
from fractions import Fraction
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.event_engine import EventQueue, EventType as E, Simulator, PRIORITY
from r20_6g_tsn.model.resources import Opportunity
from r20_6g_tsn.model.traffic import Packet, PacketSpec, State
from r20_6g_tsn.model.timebase import ms_to_ticks, ticks_to_ms, symbol_boundaries


class EventContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config()

    def sim(self, sequence=(True,), generation=0):
        sim = Simulator(self.config, {'p': sequence})
        sim.add_trace([PacketSpec('p', generation, 30720)])
        return sim

    def test_exact_tick_conversions_and_symbols(self):
        self.assertEqual(ms_to_ticks(Fraction(1781, 7680)), 7124)
        self.assertEqual(ms_to_ticks(0.23190104166666667), 7124)
        self.assertEqual(ms_to_ticks('0.125'), 3840)
        self.assertEqual(ticks_to_ms(30720), Fraction(1))
        self.assertEqual(symbol_boundaries(self.config.symbol_lengths)[7:9], (7688, 8784))
        self.assertEqual(symbol_boundaries(self.config.symbol_lengths)[-1], 15360)

    def test_non_tick_times_cannot_be_silently_rounded(self):
        for value in [0.00001, Fraction(1, 1000), True, float('nan'), -1]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ms_to_ticks(value)

    def test_internal_float_tick_rejected(self):
        with self.assertRaises(ValueError):
            replace(self.config, preparation_ticks=7124.0)
        for value in [1.0, True, -1]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                EventQueue().schedule(value, E.GENERATE, 'p')

    def test_same_tick_priority_and_stable_packet_id(self):
        q = EventQueue()
        for kind, pid in [(E.DEADLINE_CHECK, 'p'), (E.UL_OPPORTUNITY, None),
                          (E.CQF_ENQUEUE, 'p'), (E.CQF_GATE, None),
                          (E.PREP_COMPLETE, 'p'), (E.FEEDBACK, 'p'),
                          (E.GENERATE, 'z'), (E.GENERATE, 'a'), (E.DELIVERED, 'p'), (E.DECODE_COMPLETE, 'p')]:
            q.schedule(100, kind, pid)
        actual = [q.pop().kind for _ in range(10)]
        self.assertEqual(actual, [E.DECODE_COMPLETE, E.DELIVERED, E.GENERATE, E.GENERATE,
                                  E.FEEDBACK, E.PREP_COMPLETE, E.CQF_GATE, E.CQF_ENQUEUE,
                                  E.UL_OPPORTUNITY, E.DEADLINE_CHECK])
        q = EventQueue()
        q.schedule(0, E.GENERATE, 'z'); q.schedule(0, E.GENERATE, 'a')
        self.assertEqual([q.pop().packet_id, q.pop().packet_id], ['a', 'z'])

    def test_retroactive_same_tick_phase_rejected(self):
        q = EventQueue(); q.schedule(100, E.CQF_GATE); q.pop()
        with self.assertRaises(ValueError):
            q.schedule(100, E.DECODE_COMPLETE, 'p')
        with self.assertRaises(ValueError):
            q.schedule(99, E.DEADLINE_CHECK, 'p')

    def test_prep_completion_at_opportunity_can_transmit(self):
        sim = self.sim(generation=564)
        sim.run()
        p = sim.packets['p']
        self.assertEqual(p.ready_tick, 7688)
        self.assertEqual(p.first_tx_tick, 7688)
        at = [e['event'] for e in sim.log if e['tick'] == 7688]
        self.assertLess(at.index(E.PREP_COMPLETE.value), at.index(E.UL_OPPORTUNITY.value))

    def test_feedback_at_opportunity_does_not_skip_preparation(self):
        sim = self.sim((False, True))
        extra = Opportunity('feedback_tick_probe', 13168, 15360, tuple(range(12)), 2, 350)
        sim.queue.schedule(13168, E.UL_OPPORTUNITY, opportunity_id=extra.opportunity_id, opportunity=extra)
        sim.run()
        self.assertEqual(sim.packets['p'].retransmission_tick, 20856)
        at = [e['event'] for e in sim.log if e['tick'] == 13168]
        self.assertLess(at.index(E.FEEDBACK.value), at.index(E.UL_OPPORTUNITY.value))
        self.assertNotIn(E.TX_START.value, at)

    def test_decode_at_deadline_is_not_application_delivery(self):
        # Gateway and CQF are not complete when decoding finishes at tick10976.
        sim = Simulator(self.config, {'p': (True,)})
        sim.add_trace([PacketSpec('p', 0, 10976)])
        # Admission correctly rejects a known-infeasible end-to-end attempt.
        sim.run()
        self.assertEqual(sim.packets['p'].attempt_count, 0)
        self.assertFalse(sim.packets['p'].on_time)

    def test_generation_gate_same_tick_uses_next_batch(self):
        sim = Simulator(self.config)
        specs = [PacketSpec('a', 0, 30720), PacketSpec('b', 15360, 30720)]
        sim.add_gateway_trace(specs, {'a': 12512, 'b': 15360})
        sim.run()
        self.assertEqual(sim.packets['a'].cqf_service_tick, 15360)
        self.assertEqual(sim.packets['b'].cqf_service_tick, 19200)
        at = [e['event'] for e in sim.log if e['tick'] == 15360]
        self.assertLess(at.index(E.GENERATE.value), at.index(E.CQF_GATE.value))
        self.assertLess(at.index(E.CQF_GATE.value), at.index(E.CQF_ENQUEUE.value))

    def test_all_logged_times_integer_and_monotonic_phases(self):
        sim = self.sim((False, True)); sim.run()
        keys = [(e['tick'], e['priority']) for e in sim.log]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(type(e['tick']) is int for e in sim.log))
        for event in sim.log:
            self.assertEqual(event['priority'], PRIORITY[E(event['event'])])

    def test_packet_transitions_and_attempts_are_guarded(self):
        packet = Packet(PacketSpec('p', 0, 30720))
        with self.assertRaises(ValueError):
            packet.transition(State.DELIVERED, 1)
        sim = self.sim((False, True)); sim.run()
        p = sim.packets['p']
        self.assertEqual([a.number for a in p.attempts], [1, 2])
        self.assertEqual(p.current_state, State.DELIVERED)
        attempts = [x['attempt'] for x in p.state_history]
        self.assertEqual(attempts, sorted(attempts))
        with self.assertRaises(ValueError):
            p.transition(State.READY, 30721)
        changes = [(e['tick'], e['state_before'], e['state_after']) for e in sim.log
                   if e['packet_id'] == 'p' and e['state_before'] != e['state_after'] and e['state_before'] is not None]
        self.assertEqual(changes, [(h['tick'], h['before'], h['after']) for h in p.state_history])

    def test_trace_order_cannot_change_fixed_tie_arbitration(self):
        specs = [PacketSpec('b', 0, 30720), PacketSpec('a', 0, 30720)]
        exports = []
        for inputs in [specs, specs[::-1]]:
            sim = Simulator(self.config, {'a': (True,), 'b': (True,)})
            sim.add_trace(inputs); sim.run(); exports.append(sim.export())
        self.assertEqual(exports[0], exports[1])

    def test_duplicate_trace_id_rejected_before_simulation(self):
        sim = self.sim()
        with self.assertRaises(ValueError):
            sim.add_trace([PacketSpec('p', 0, 30720)])

    def test_paused_clock_cannot_accept_events_in_observed_past(self):
        sim = self.sim()
        sim.run(until_tick=8000)
        sim.queue.schedule(7999, E.DEADLINE_CHECK, 'p')
        with self.assertRaises(ValueError):
            sim.run()


if __name__ == '__main__':
    unittest.main()
