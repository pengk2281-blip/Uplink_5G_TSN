"""Bounded deterministic timing fixtures, not business or learning evidence."""
import copy
import json
import unittest
from unittest.mock import patch

from r20_6g_tsn.research import standard_nr_kj1_bearer_v1 as B
from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
from r20_6g_tsn.research.standard_nr_kj1_explicit_timing_v1 import (
    ExplicitTimingRuntime, TimingPoint,
)


def point(tick, label='manually specified boundary fixture, not a measured delay'):
    return TimingPoint(tick, 'technical_fixture', label)


def cg_plans(ms):
    return {f'CG:{e}:{cls}': point(R.span(e, 1, 2)[0], 'explicit TX-start CG fixture')
            for e in range(ms) for _, cls, _ in R.periodic_owner(e)}


def runtime(ms=3, *, mode='IDEAL_STRUCTURE', outcomes=None, plans=None):
    return ExplicitTimingRuntime(horizon_end_tick=ms*R.MS,
        cg_configuration=point(0, 'already valid CG at fixture initialization'),
        cg_assemblies=cg_plans(ms) if plans is None else plans,
        mode=mode, outcomes=outcomes)


def full(key='full', *, ue=5, epoch=0, pid=1, ndi=0):
    return R.Grant(key, ue, epoch, 1, 4, 24, 12, pid, ndi, epoch, 'first', 1)


def inject(r, *, available=0, generation=0, ue=5, cls='E2', token='private-event'):
    r.inject_message(ue, cls, generation, token, availability=point(available))


class ExplicitTimingTests(unittest.TestCase):
    def test_availability_is_required_and_never_inferred_from_N2(self):
        r = runtime()
        with self.assertRaises(TypeError):
            r.inject_message(5, 'E2', 0, 'missing')
        with self.assertRaises(ValueError):
            r.inject_message(5, 'E2', 0, 'none', availability=None)
        with self.assertRaises(ValueError):
            r.inject_message(5, 'E2', 100, 'backwards', availability=point(99))

    def test_timing_inputs_reject_missing_provenance_and_noninteger_ticks(self):
        for args in ((0, 'technical_fixture', ''),
                     (True, 'technical_fixture', 'fixture'),
                     (1.0, 'technical_fixture', 'fixture'),
                     (0, 'standard_default', 'not an application timing source')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TimingPoint(*args)

    def test_CG_requires_complete_explicit_assembly_plan(self):
        with self.assertRaisesRegex(ValueError, 'complete_CG'):
            runtime(plans={})
        plans = cg_plans(3)
        plans['CG:0:A0'] = point(R.span(0, 1, 2)[0]+1)
        with self.assertRaisesRegex(ValueError, 'CG_assembly_outside'):
            runtime(plans=plans)

    def test_no_BSR_SR_or_protocol_queue_before_L2_release(self):
        r = runtime()
        inject(r, available=8000)
        r.advance(7999)
        self.assertNotIn(5, r._ues)
        self.assertFalse(any(row.get('ue') == 5 for _, row in r.public_records()))
        r.advance(8000)
        self.assertTrue(r._ues[5].bsr_pending)
        self.assertTrue(r._ues[5].sr_pending)
        self.assertEqual(r._ues[5].buffer_bytes()[1], 23)
        self.assertEqual(r._ues[5].queues[1][0].generation_tick, 0)
        self.assertEqual(r._ues[5].queues[1][0].deadline_tick, 2*R.MS)

    def test_availability_after_original_deadline_keeps_denominator(self):
        r = runtime()
        inject(r, available=2*R.MS+1)
        r.advance(3*R.MS)
        self.assertEqual(r.validation()['generated'], 1)
        self.assertFalse(r.validation()['deliveries'])
        self.assertFalse(r._ue(5).sr_pending)
        self.assertEqual(r._ue(5).buffer_bytes()[1], 0)
        self.assertIn('private-event', r._expired)

    def test_dynamic_assembly_requires_valid_interval_before_resource_charge(self):
        r = runtime()
        g = full()
        for q in (None, point(g.control[1]-1), point(g.interval[0]+1)):
            with self.subTest(q=q), self.assertRaises(ValueError):
                r.issue(g, assembly=q)
        self.assertEqual(r.costs['DCI'], 0)

    def test_N2_remains_independent_and_short_control_gap_is_rejected(self):
        r = runtime()
        bad = R.Grant('bad-N2', 5, 0, 0, 3, 36, 12, 1, 0, 0, 'first', 0)
        with self.assertRaisesRegex(ValueError, 'N2_not_ready'):
            r.issue(bad, assembly=point(bad.control[1]))
        self.assertEqual(r.costs['DCI'], 0)

    def test_periodic_resource_protection_is_inherited(self):
        r = runtime()
        steal = R.Grant('steal', 5, 0, 1, 2, 0, 12, 1, 0, 0, 'first', 1)
        with self.assertRaisesRegex(ValueError, 'periodic_CG'):
            r.issue(steal, assembly=point(steal.control[1]))

    def test_data_available_at_assembly_boundary_is_included(self):
        r = runtime()
        g = full()
        inject(r, available=g.control[1])
        r.issue(g, assembly=point(g.control[1]))
        r.advance(g.control[1])
        self.assertEqual(r._assembled[g.grant_id].pdu.private_refs[0][0], 'private-event')
        r.advance(2*R.MS)
        self.assertEqual(r.validation()['deliveries']['private-event'], R.MS)

    def test_data_after_assembly_cannot_fill_empty_frozen_PDU(self):
        r = runtime()
        g = full()
        inject(r, available=10000)
        r.issue(g, assembly=point(g.control[1]))
        r.advance(10000)
        self.assertIsNone(r._assembled[g.grant_id].pdu)
        self.assertTrue(r._ues[5].sr_pending)
        self.assertNotIn(g.grant_id, r._received_new)
        r.advance(g.interval[1]+R.DECODE+1)
        self.assertFalse(r.validation()['deliveries'])
        self.assertEqual(r.costs['DG_reserved_PRB_symbols'], 24)
        self.assertEqual(r.costs['DCI'], 1)
        self.assertEqual(r.costs['actual_PUSCH_transmissions'], 0)

    def test_regular_BSR_can_be_frozen_without_application_N2_gate(self):
        r = runtime()
        inject(r)
        g = R.Grant('report', 5, 0, 1, 4, 24, 2, 1, 0, 0, 'first', 1)
        r.issue(g, assembly=point(g.control[1]))
        r.advance(g.control[1])
        pdu = r._assembled[g.grant_id].pdu
        self.assertIsNotNone(pdu)
        self.assertTrue(pdu.contains_bsr)
        self.assertFalse(pdu.private_refs)
        self.assertLess(g.control[1], R.PREP)
        self.assertTrue(r._ues[5].bsr_pending)  # Not cancelled at assembly.
        r.advance(g.interval[0])
        self.assertFalse(r._ues[5].bsr_pending)

    def test_later_arrival_survives_old_frozen_BSR_cancellation(self):
        r = runtime()
        inject(r, ue=0, cls='A0', token='private-A0')
        inject(r, ue=0, token='private-E2', available=17569)
        g = full(ue=0)
        r.issue(g, assembly=point(g.control[1]))
        r.advance(g.control[1])
        raw = r._assembled[g.grant_id].pdu.raw
        self.assertEqual({x[0] for x in r._assembled[g.grant_id].pdu.private_refs}, {'private-A0'})
        r.advance(g.interval[0])
        self.assertTrue(r._ues[0].bsr_pending)
        self.assertTrue(r._ues[0].sr_pending)
        self.assertEqual(r._ues[0].buffer_bytes()[1], 23)
        self.assertEqual(r._assembled[g.grant_id].pdu.raw, raw)

    def test_failed_first_TX_and_same_TB_retry_complete_at_original_deadline(self):
        r = runtime(mode='EXPLICIT_TECHNICAL', outcomes={'first': False, 'retry': True})
        inject(r)
        g = full('first')
        r.issue(g, assembly=point(g.interval[0]))
        r.advance(g.interval[1]+R.DECODE+1)
        raw = r._assembled['first'].pdu.raw
        due = r._retx_bsr[5]
        self.assertFalse(r._ues[5].bsr_pending)  # CRC failure does not undo local cancellation.
        retry = full('retry', epoch=1)
        r.issue(retry, assembly=point(retry.interval[0]), mode='retx')
        r.advance(2*R.MS)
        self.assertEqual(r._assembled['retry'].pdu.raw, raw)
        self.assertEqual(r._retx_bsr[5], due)
        self.assertEqual(r.validation()['deliveries']['private-event'], 2*R.MS)
        self.assertEqual(r.costs['DCI'], 2)
        self.assertEqual(r.costs['DG_reserved_PRB_symbols'], 48)

    def test_retransmission_cannot_resize_original_TB(self):
        r = runtime(mode='EXPLICIT_TECHNICAL', outcomes={'first': False})
        inject(r)
        g = R.Grant('first', 5, 0, 1, 4, 24, 2, 1, 0, 0, 'first', 1)
        r.issue(g, assembly=point(g.interval[0]))
        r.advance(g.interval[1]+R.DECODE+1)
        retry = full('wrong-size', epoch=1)
        r.issue(retry, assembly=point(retry.interval[0]), mode='retx')
        with self.assertRaisesRegex(ValueError, 'original_HARQ_NDI_TBS'):
            r.advance(retry.interval[0])

    def test_report_then_two_byte_fragment_and_tail_reassemble_same_message(self):
        r = runtime()
        inject(r)
        report = R.Grant('report', 5, 0, 1, 4, 24, 2, 1, 0, 0, 'first', 1)
        fragment = R.Grant('fragment', 5, 1, 0, 3, 36, 2, 2, 0, 0, 'late', 2)
        tail = full('tail', epoch=1, pid=3)
        # Three legal preauthorizations are fixed before any reception; this
        # fixture supplies no future feedback to a controller.
        for g in (report, fragment, tail):
            r.issue(g, assembly=point(g.interval[0]))
        r.advance(fragment.interval[1]+R.DECODE+1)
        self.assertEqual(r._assembled['fragment'].pdu.private_refs[0][4], 2)
        self.assertFalse(r.validation()['deliveries'])
        r.advance(2*R.MS)
        self.assertEqual(r._assembled['tail'].pdu.private_refs[0][4], 21)
        self.assertEqual(r.validation()['deliveries'], {'private-event': 2*R.MS})

    def test_SR_exhaustion_still_exits_without_free_random_access(self):
        r = runtime()
        inject(r)
        r.advance(0)
        r._sr_count[5] = 4  # Explicit bounded state-machine limit fixture.
        with self.assertRaisesRegex(ValueError, 'unmodelled_RA'):
            r.advance(R.MS+3304)
        self.assertEqual(r.costs['DCI'], 0)

    def test_late_retry_never_extends_application_deadline(self):
        r = runtime(4, mode='EXPLICIT_TECHNICAL', outcomes={'first': False, 'late': True})
        inject(r)
        first = full('first')
        r.issue(first, assembly=point(first.interval[0]))
        r.advance(first.interval[1]+R.DECODE+1)
        late = full('late', epoch=2)
        r.issue(late, assembly=point(late.interval[0]), mode='retx')
        r.advance(4*R.MS)
        self.assertEqual(r._messages['private-event'].deadline_tick, 2*R.MS)
        finish = r.validation()['deliveries'].get('private-event')
        self.assertTrue(finish is None or finish > 2*R.MS)
        self.assertEqual(r.validation()['generated'], 1)

    def test_strict_public_feedback_and_private_timing_isolation(self):
        r = runtime()
        inject(r)
        g = full()
        r.issue(g, assembly=point(g.interval[0]))
        ready = g.interval[1]+R.DECODE
        r.advance(ready)
        self.assertFalse(any(x.get('grant_id') == 'full' for _, x in r.public_records()))
        r.advance(ready+1)
        public = repr(r.public_records())
        self.assertIn('full', public)
        for secret in ('private-event', 'availability', 'assembly', 'generation_tick', 'deadline_tick'):
            self.assertNotIn(secret, public)

    def test_old_runner_without_explicit_assembly_fails_closed(self):
        r = runtime()
        with self.assertRaises(TypeError):
            r.issue(full())
        r.advance(1)
        with self.assertRaisesRegex(ValueError, 'source_registration'):
            inject(r, generation=R.MS, available=R.MS)

    def test_original_runtime_parity_when_old_gate_is_inactive(self):
        profile = json.loads(R.PROFILE.read_text(encoding='utf-8'))
        with patch.object(R, 'load_profile', side_effect=lambda: copy.deepcopy(profile)):
            old = F.FineRuntime(mode='IDEAL_STRUCTURE')
        new = runtime()
        old.inject_message(5, 'E2', 0, 'private-event')
        inject(new)
        g = full()
        old.issue(g)
        new.issue(g, assembly=point(g.interval[0]))
        for tick in (g.control[1]+1, 8000, g.interval[0], R.MS, 2*R.MS):
            old.advance(tick)
            new.advance(tick)
        self.assertEqual(new.validation(), old.validation())
        self.assertEqual(new.public_records(), old.public_records())
        self.assertEqual(new.trace, old.trace)

    def test_registered_early_window_pair_is_a_local_semantic_witness(self):
        profile = json.loads(R.PROFILE.read_text(encoding='utf-8'))
        with patch.object(R, 'load_profile', side_effect=lambda: copy.deepcopy(profile)):
            old = F.FineRuntime(mode='IDEAL_STRUCTURE')
        new = runtime()
        old.inject_message(5, 'E2', R.MS, 'private-event')
        inject(new, generation=R.MS, available=R.MS)
        g = R.Grant('early', 5, 1, 0, 3, 36, 12, 1, 0, 0, 'late', 2)
        self.assertGreaterEqual(g.interval[0]-g.control[1], R.PREP)
        self.assertLess(g.interval[0]-R.MS, R.PREP)
        old.issue(g)
        new.issue(g, assembly=point(g.interval[0]))
        old.advance(2*R.MS)
        new.advance(2*R.MS)
        self.assertFalse(old.validation()['deliveries'])
        self.assertEqual(new.validation()['deliveries']['private-event'], 3*R.MS//2)
        self.assertEqual(old.costs['DCI'], new.costs['DCI'])
        self.assertEqual(old.costs['DG_reserved_PRB_symbols'], new.costs['DG_reserved_PRB_symbols'])


if __name__ == '__main__':
    unittest.main()
