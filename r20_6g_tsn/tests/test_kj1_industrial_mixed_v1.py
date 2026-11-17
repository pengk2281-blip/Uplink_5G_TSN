from dataclasses import replace
import unittest

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as model
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import Message
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule


class WaitUntil:
    def __init__(self, start_us, second_slot=False):
        self.start = start_us * model.US
        self.offset = int(second_slot)

    def choose(self, state):
        if state.tick >= self.start:
            return next((a for a in state.legal_actions() if a.slot % 2 == self.offset), None)
        return None


def episode(messages, policy, horizon_us, mcs=7, failed=()):
    return model.Episode(model.Profile.create('control', mcs), messages, policy,
                         horizon=horizon_us * model.US, failed=failed)


def finish(e):
    while not e.complete:
        e.step()
    return e.result()


class IndustrialMigrationTests(unittest.TestCase):
    def test_generation_at_snapshot_and_strict_feedback_boundary(self):
        e = episode([Message(12, 0, 4500)], Rule('oldest'), 30000)
        e.runtime.advance(5000 * model.US)
        self.assertEqual(e.port.drain(), ())
        e.runtime.advance(5000 * model.US + 1)
        records = e.port.drain()
        self.assertEqual(records, ((5000000, ('sr', (4500000, (12,), ()))),))
        self.assertEqual(e.port.drain(), ())

    def test_second_event_reopens_and_positive_repeats_keep_one_obligation(self):
        messages = [Message(12, 0, 4500), Message(12, 1, 30000)]
        e = episode(messages, WaitUntil(15500), 55000)
        for _ in range(3):
            e.step()
        self.assertEqual(tuple(e.public.pending), (12,))
        self.assertEqual(e.public.pending[12].first_us, 4500)
        self.assertEqual(e.public.committed, {})
        e.step()
        self.assertEqual(set(e.public.committed), {12})
        results = finish(e)
        self.assertTrue(all(ok for _, ok in results.values()))
        self.assertEqual(e.runtime.sent, {messages[0]: 6, messages[1]: 14})
        self.assertEqual(e.runtime.resource['positive_sr'], 4)
        self.assertEqual(e.public.max_inflight_at_control, 0)

    def test_old_sr_targets_live_new_head_or_charged_empty_grant(self):
        old, new = Message(12, 0, 4500), Message(12, 1, 24600)
        for arrival in (new, None):
            with self.subTest(new_head=arrival):
                e = episode([old] + ([arrival] if arrival else []), WaitUntil(25500), 50000)
                result = finish(e)
                self.assertEqual(e.runtime.trace[4][1], ())
                # At the exact deadline 24.5 ms the old packet already expired.
                self.assertFalse(result[old][1])
                if arrival:
                    # The next signal is for the new record, at 29.5 ms.
                    self.assertEqual(e.runtime.sent[new], 12)
                else:
                    self.assertEqual(len(e.grant_log), 0)
        # A 24.5 ms snapshot still refers to old. It expires before TX.
        old = Message(12, 0, 4600)
        for messages in ([old, new], [old]):
            e = episode(messages, WaitUntil(25500), 50000)
            result = finish(e)
            self.assertEqual(e.runtime.sr_heads[4][12], old)
            self.assertEqual(len(e.grant_log), 1)
            self.assertEqual(e.runtime.resource['dci_cce'], 4)
            self.assertEqual(e.runtime.resource['dg_reserved_prb_symbols'], 15 * 12)
            self.assertFalse(result[old][1])
            self.assertEqual(e.runtime.resource['empty_dg'], int(len(messages) == 1))
            if len(messages) == 2:
                self.assertEqual(e.runtime.sent[new], 10)
                self.assertTrue(result[new][1])

    def test_ungranted_silent_ue_and_illegal_physical_grant_rejected(self):
        e = episode([Message(12, 0, 4500)], WaitUntil(99999), 30000, mcs=9)
        e.step()
        e.step()
        first, second = e.public.legal_actions()
        for bad in (replace(first, ue=13), replace(first, rb=first.rb + 1), replace(first, width=10),
                    replace(first, pid=1), replace(first, slot=first.slot + 2)):
            with self.assertRaises(ValueError):
                e.port.submit(bad)
        e.port.submit(second)
        e.public.commit(second)
        self.assertEqual(e.public.legal_actions(), ())
        with self.assertRaises(ValueError):
            e.port.submit(first)
        finish(e)

    def test_failed_state_has_no_legal_timely_retry_and_event_still_completes(self):
        state, event = Message(0, 0, 0), Message(12, 0, 4500)
        e = episode([state, event], Rule('oldest'), 30000, failed={(0, 0)})
        results = finish(e)
        self.assertEqual(results[state], (None, False))
        self.assertNotIn(state, e.runtime.decoded)
        self.assertTrue(results[event][1])
        self.assertIn((4500000, ('radio', (0, 4000000, False))), e.runtime._public)
        self.assertEqual(e.runtime.resource['cg_actual_prb_symbols'], 9 * 12)
        next_grant = model.Grant(12, 2, 27, 15, 0)
        self.assertGreater(next_grant.interval[0], state.due * model.US)

    def test_late_radio_success_is_settled_at_original_deadline(self):
        msg = Message(12, 0, 5000)
        e = episode([msg], WaitUntil(20500, second_slot=True), 30000)
        while e.index < 5:
            e.step()
        self.assertNotIn(msg, e.journal)
        e.step()  # 25.5 ms: deadline elapsed; event gate still shut.
        self.assertEqual(e.journal[msg], (None, False))
        self.assertIn(msg, e.runtime.decoded)
        self.assertEqual(finish(e)[msg], (25512160, False))

    def test_public_contract_rejects_invalid_streams(self):
        bad = [[Message(12, 0, 0), Message(12, 0, 20100)], [Message(6, 0, 0)],
               [Message(13, 0, 0), Message(13, 1, 19000)]]
        for stream in bad:
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                episode(stream, Rule('oldest'), 45000)

    def test_gate_boundaries_whole_frame_and_deterministic_fifo(self):
        g, end = model.GATE_START, model.GATE_START + model.GATE_WIDTH
        self.assertEqual(model.wire_finish(end - 1360, True), end)
        self.assertEqual(model.wire_finish(end - 1359, True), g + model.CYCLE + 1360)
        self.assertEqual(model.wire_finish(g - 2160, False), g)
        self.assertEqual(model.wire_finish(g - 2159, False), end + 2160)
        self.assertEqual(model.wire_finish(end, False), end + 2160)
        e = episode([Message(13, 0, 0), Message(12, 0, 0)], Rule('oldest'), 25000, mcs=9)
        finish(e)
        r = e.runtime
        self.assertEqual(r.decoded[Message(12, 0, 0)], r.decoded[Message(13, 0, 0)])
        self.assertEqual(r.egress.gated[Message(13, 0, 0)] - r.egress.gated[Message(12, 0, 0)], 2160)

    def test_recovery_boundary_terminates_without_business_settlement(self):
        messages = [Message(12, seq, seq * 20000) for seq in range(5)]
        e = episode(messages, WaitUntil(999999), 105000, mcs=4)
        with self.assertRaises(model.RecoveryBoundary):
            finish(e)
        self.assertEqual(e.runtime.max_run, 17)
        self.assertFalse(e.complete)
        with self.assertRaises(ValueError):
            e.result()


if __name__ == '__main__':
    unittest.main()
