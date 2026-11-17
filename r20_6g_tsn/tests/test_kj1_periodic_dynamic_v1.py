from fractions import Fraction
import unittest

from r20_6g_tsn.research import kj1_periodic_dynamic_v1 as d
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic
from tools.check_kj1_event_harq import Controller


def complete(ep):
    while not ep.complete:
        ep.step()
    return ep.result()


class JointGrantTests(unittest.TestCase):
    def test_fixed_calendar_matches_parent_to_each_frame_and_grant(self):
        clock = d.harq.cross.Clock('test', freeze_us=500, notify_us=500)
        radio = d.harq.Radio(104000, Fraction(7382, 82608), Fraction(1, 7380))
        periodic, events = make_traffic('control', 4000)
        messages = periodic + events
        old = d.harq.Episode(d.air.Profile.create('control', 7), messages, Controller('lookahead'), clock, radio)
        fixed = d.Episode(d.Profile.create('control', 7, fixed=True), messages, Controller('lookahead'), clock, radio)
        self.assertEqual(complete(old), complete(fixed))
        self.assertEqual(old.runtime.attempts, fixed.runtime.attempts)
        self.assertEqual(old.grant_log, fixed.grant_log)
        self.assertEqual(old.runtime.egress.always_open, fixed.runtime.egress.always_open)
        for name, cost in old.runtime.resource.items():
            self.assertEqual(cost, fixed.runtime.resource[name], name)

    def test_skip_alternating_state_generations_and_account(self):
        periodic, _ = make_traffic('control', 4000)
        observations = {}

        class Scripted:
            def choose(self, s):
                batch = s.tick // d.air.CYCLE
                observations.setdefault(batch, dict(s.previous_timely))
                return next((g for g in s.legal_actions()
                             if g.ue < 12 and g.slot % 2 == 0 and not (g.ue == 2 and batch % 4 == 2)), None)

        clock = d.harq.cross.Clock('test', freeze_us=500, notify_us=500)
        ep = d.Episode(d.Profile.create('control', 7, fixed=False), periodic, Scripted(), clock,
                       d.harq.Radio(0, Fraction(0), Fraction(0)))
        journal = complete(ep)
        self.assertFalse(observations[4][2])
        self.assertTrue(observations[2][2])
        self.assertTrue(observations[4][5])
        for m, (_, ok) in journal.items():
            self.assertEqual(ok, m.ue != 2 or m.seq % 2 == 0)
        c = ep.runtime.resource
        self.assertEqual(c['cg_reserved_prb_symbols'], 205 * 4 * 108)
        self.assertEqual(c['cg_actual_prb_symbols'], 800 * 108)
        self.assertEqual(c['dg_state_actual_prb_symbols'], 350 * 108)
        self.assertEqual(c['dci_cce'], 350 * 4)
        self.assertEqual(c['periodic_crc_notifications'], 1150)
        self.assertEqual(c['crc_notification_wait_ns'], 1150 * 500000)
