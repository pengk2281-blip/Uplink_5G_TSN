import gzip
import json
from fractions import Fraction
import unittest

from r20_6g_tsn.research import kj1_industrial_event_harq_v1 as h
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import Message, make_traffic
from tools.check_kj1_event_harq import Controller, PROFILE, ROOT


class ByRound:
    def __init__(self, both=False):
        self.both = both

    def fails(self, ue, slot, attempt):
        return self.both or attempt == 1


def episode(messages, lag=0, radio=None):
    return h.Episode(PROFILE, messages, Controller('retry_first'),
                     h.cross.Clock('test', freeze_us=500, notify_us=lag), radio or ByRound())


class HarqTests(unittest.TestCase):
    def test_unchanged_legacy_grants_reproduce_every_frozen_endpoint(self):
        path = ROOT / 'r20_6g_tsn/artifacts/kj1_industrial_autonomous_ppo_v1_20261114/heldout_traces.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            old = json.loads(next(f))
        self.assertEqual((old['seed'], old['arm']), (4000, 'rule'))
        status, events = make_traffic('control', 4000)
        ep = episode(status + events, radio=h.Radio(1, Fraction(0), Fraction(0)))
        class Saved:
            rows = {b: iter(steps) for b, steps in old['batches']}

            def choose(self, state):
                code, _, _ = next(self.rows[state.tick // h.air.CYCLE])
                if code == 24:
                    return None
                return next(g for g in state.legal_actions() if not g.retry and
                            2 * (g.ue - 12) + g.slot % 2 == code)
        ep.policy = Saved()
        while not ep.complete:
            ep.step()
        journal = ep.result()
        for ue, seq, born, due, slot, decoded, gated, open_end, on_time in old['messages']:
            m = Message(ue, seq, born)
            self.assertEqual((ep.runtime.sent.get(m), ep.runtime.decoded.get(m), *journal[m]),
                             (slot, decoded, gated, on_time))
            self.assertEqual(ep.runtime.egress.always_open.get(m), open_end)

    def test_empty_first_tx_can_create_public_undecoded_obligation(self):
        status, events = make_traffic('control', 4000)
        ep = episode(status + events, radio=h.Radio(1, Fraction(0), Fraction(0)))
        for _ in range(18):
            ep.step()
        self.assertTrue(any(g[2] and not g[5] for g in ep.runtime.attempts))

    def test_failed_tb_bytes_deadline_and_strict_notification_boundary(self):
        m = Message(12, 0, 4400)
        outcomes = []
        for lag in (0, 499, 500):
            ep = episode([m], lag)
            while not ep.complete:
                ep.step()
            journal = ep.result()
            outcomes.append((ep.runtime.attempts, journal[m]))
        for attempts, end in outcomes[:2]:
            self.assertEqual([r[5:] for r in attempts], [(1, 0, False), (2, 0, True)])
            self.assertEqual(attempts[0][3:5], attempts[1][3:5])
            self.assertEqual(end, (20002160, True))
        self.assertEqual(len(outcomes[-1][0]), 1)
        self.assertEqual(outcomes[-1][1], (None, False))

    def test_second_failure_exhausts_ordinal(self):
        ep = episode([Message(12, 0, 4400)], radio=ByRound(both=True))
        while not ep.complete:
            ep.step()
        self.assertEqual(ep.result()[Message(12, 0, 4400)], (None, False))
        self.assertEqual([r[5] for r in ep.runtime.attempts], [1, 2])
        self.assertEqual(ep.runtime.resource['dg_actual_prb_symbols'], 360)

    def test_empty_buffer_regrant_can_send_real_new_head_or_skip(self):
        for fresh in (False, True):
            msgs = [Message(12, 0, 4400)] if fresh else []
            ep = episode(msgs, radio=h.Radio(0, Fraction(0), Fraction(1)))
            r = ep.runtime
            g = h.Grant(12, 2, 27, 15, 0, 0, True)
            r.advance(9000000)
            r._transmit(9000000, g)
            r.advance(9500000)
            row = r.attempts[-1]
            self.assertEqual((row[5], row[7]), (1, True) if fresh else (0, False))
            self.assertEqual(r.resource['regrant_empty_buffer'], 1)
            self.assertEqual(r.resource['dg_actual_prb_symbols'], 180 if fresh else 0)

    def test_model_rejects_early_feedback_and_old_ndi_as_first_grant(self):
        ep = episode([Message(12, 0, 4400)])
        ep.step()
        ep.step()
        ep.step()
        with self.assertRaises(ValueError):
            ep.runtime.submit(h.Grant(12, 5, 27, 15, 0, 0, True))
        s = h.State(PROFILE, ep.runtime.clock)
        with self.assertRaises(ValueError):
            s.observe(5000000, [(5000000, ('sr', (4500000, (), ())))])

    def test_source_matching_uses_scheduled_round_and_rejects_ambiguous_keys(self):
        from tools.check_kj1_event_harq import source_counts
        raw = (b'1.000000 U pusch.sched rnti=8,sfn=1,slot=2,hpid=1,round=0,tbs=250\n'
               b'1.001000 U phy.nok rnti=8,sfn=1,slot=2,hpid=1,rnd=0,tbs=250\n'
               b'1.002000 U pusch.sched rnti=8,sfn=1,slot=5,hpid=1,round=1,tbs=250\n'
               b'1.003000 U phy.ok rnti=8,sfn=1,slot=5,hpid=1,rnd=0,tbs=250\n')
        counts = source_counts(raw)
        self.assertEqual([counts[k] for k in ('first_fail','linked_second','linked_second_fail',
                                              'phy_round_differs')], [1,1,0,1])
        with self.assertRaises(ValueError):
            source_counts(raw[:raw.index(b'1.001000')] + raw)

    def test_tail_settles_last_notification_without_an_extra_batch(self):
        status, events = make_traffic('control', 8202)
        ep = episode(status + events, 500, h.Radio(18202, Fraction(7382,82608), Fraction(1,7380)))
        while not ep.complete:
            ep.step()
        self.assertEqual(len(ep.result()), len(status)+len(events))
        self.assertFalse(ep.public.committed or ep.port.queue)
        self.assertTrue(all(g[0] < ep.horizon for g in ep.grant_log))


if __name__ == '__main__':
    unittest.main()
