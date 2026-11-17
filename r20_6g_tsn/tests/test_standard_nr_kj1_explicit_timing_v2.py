"""V1 regressions plus independent counterexamples for the V2 kernel."""
import unittest
from unittest.mock import patch
from r20_6g_tsn.tests import test_standard_nr_kj1_explicit_timing_v1 as old
from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v2 as V2

R, point, full, inject = old.R, old.point, old.full, old.inject


class TimingV2Tests(old.ExplicitTimingTests):
    def setUp(self):
        self.runtime_patch = patch.object(old, 'ExplicitTimingRuntime', V2.ExplicitTimingRuntime)
        self.runtime_patch.start()
        self.addCleanup(self.runtime_patch.stop)

    def test_BSR_generation_restarts_timer_and_TX_does_not(self):
        r = old.runtime()
        inject(r)
        g = full()
        r.issue(g, assembly=point(8000))
        r.advance(g.control[1])
        delta = r.profile['mac_and_bearer']['retx_bsr_timer_ticks']
        self.assertEqual(r._retx_bsr[5], g.control[1]+delta)
        r.advance(8000)
        self.assertTrue(r._assembled[g.grant_id].pdu.contains_bsr)
        self.assertEqual(r._retx_bsr[5], 8000+delta)
        r.advance(g.interval[0])
        self.assertEqual(r._retx_bsr[5], 8000+delta)

    def test_exact_timer_expiry_and_stale_event_do_not_depend_on_SR_occasion(self):
        r = old.runtime(12)
        inject(r)
        inject(r, token='later', generation=10*R.MS, available=10*R.MS)
        g = full()
        r.issue(g, assembly=point(8000))
        due = 8000+r.profile['mac_and_bearer']['retx_bsr_timer_ticks']
        r.advance(due-1)
        self.assertEqual(r._retx_bsr[5], due)
        self.assertFalse(any(e.get('reason') == 'retx' for e in r._sr_audit[5]))
        r.advance(due)
        events = [e for e in r._sr_audit[5] if e.get('reason') == 'retx']
        self.assertEqual([e['tick'] for e in events], [due])
        self.assertNotIn(5, r._retx_bsr)

    def test_overlapping_future_CG_assembly_rejected(self):
        plans = old.cg_plans(3)
        plans['CG:0:A0'] = point(0)
        plans['CG:2:A0'] = point(0)
        with self.assertRaisesRegex(ValueError, 'HARQ_assembly_lifetime_overlap'):
            old.runtime(plans=plans)

    def test_legal_early_CG_keeps_original_failed_TB(self):
        plans = old.cg_plans(3)
        plans['CG:0:A0'] = point(0)
        r = old.runtime(plans=plans, mode='EXPLICIT_TECHNICAL', outcomes={'CG:0:A0':False})
        inject(r, ue=0, cls='A0')
        r.advance(0)
        first = r._assembled['CG:0:A0']
        r.advance(first.end+R.DECODE+1)
        self.assertEqual(r._ues[0].buffers[0].raw, first.pdu.raw)
        self.assertEqual(r._ues[0].retransmit(0, first.ndi, 0, 32).raw, first.pdu.raw)

    def test_same_UE_frequency_disjoint_CG_DG_overlap_rejected_without_charge(self):
        r = old.runtime()
        g = R.Grant('overlap', 0, 0, 1, 2, 24, 12, 1, 0, 0, 'first', 1)
        with self.assertRaisesRegex(ValueError, 'same_UE_CG_DG'):
            r.issue(g, assembly=point(g.interval[0]))
        self.assertFalse(r.ledger.grants)
        self.assertEqual(r.costs['DCI'], 0)

    def test_other_UE_frequency_disjoint_CG_DG_is_allowed(self):
        r = old.runtime()
        g = R.Grant('other', 5, 0, 1, 2, 24, 12, 1, 0, 0, 'first', 1)
        r.issue(g, assembly=point(g.interval[0]))
        self.assertEqual(r.costs['DCI'], 1)

    def test_reverse_registration_cannot_bypass_DCI_order(self):
        r = old.runtime(4)
        late = R.Grant('laterDCI',5,1,1,3,36,12,2,0,1,'middle',1)
        early = R.Grant('earlierDCI',5,2,0,3,36,12,1,0,1,'first',2)
        r.issue(late, assembly=point(late.interval[0]))
        with self.assertRaisesRegex(ValueError, 'single_pool_DCI_PUSCH_order'):
            r.issue(early, assembly=point(early.interval[0]))
        self.assertEqual(r.costs['DCI'], 1)
        self.assertEqual(len(r.ledger.grants), 1)

    def test_invalid_fields_and_RNTI_rejected_before_resource_mutation(self):
        for kwargs in ({'rnti':'CS'}, {'rnti':'invented'}, {'rv':4}, {'rv':True}, {'mode':'invented'}):
            r = old.runtime()
            g = full()
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                r.issue(g, assembly=point(g.interval[0]), **kwargs)
            self.assertFalse(r.ledger.grants)
            self.assertEqual(r.costs['DCI'], 0)
        r = old.runtime()
        with self.assertRaisesRegex(ValueError, 'invalid_NDI'):
            r.issue(full(ndi=2), assembly=point(full().interval[0]))
        self.assertEqual(r.costs['DCI'], 0)

    def test_CG_key_collision_rejected_before_charge(self):
        r = old.runtime()
        g = full('CG:0:A0')
        with self.assertRaisesRegex(ValueError, 'reserved_or_invalid_grant_id'):
            r.issue(g, assembly=point(g.interval[0]))
        self.assertEqual(r.costs['DCI'], 0)

    def test_retx_label_cannot_create_missing_TB(self):
        r = old.runtime()
        g = full()
        r.issue(g, assembly=point(g.interval[0]), mode='retx')
        with self.assertRaisesRegex(ValueError, 'grant_mode_NDI_identity_mismatch'):
            r.advance(g.interval[0])

    def test_new_label_cannot_retransmit_same_NDI(self):
        r = old.runtime()
        inject(r)
        first = full()
        r.issue(first, assembly=point(first.interval[0]))
        r.advance(R.MS)
        second = full('second', epoch=1)
        r.issue(second, assembly=point(second.interval[0]), mode='new')
        with self.assertRaisesRegex(ValueError, 'grant_mode_NDI_identity_mismatch'):
            r.advance(second.interval[0])

    def test_source_identity_is_unambiguous(self):
        r = old.runtime()
        for token in (1, '', None):
            with self.assertRaisesRegex(ValueError, 'source_token'):
                inject(r, token=token)
        with self.assertRaisesRegex(ValueError, 'integer_UE'):
            inject(r, ue=True)
        self.assertEqual(r.validation()['generated'], 0)

    def test_terminal_summary_separates_registered_future_and_expired(self):
        r = old.runtime(3)
        inject(r, generation=R.MS, available=R.MS)
        first = r.terminal_summary()
        self.assertEqual(first['classes']['E2']['future'], 1)
        self.assertEqual(first['classes']['E2']['generated'], 0)
        self.assertFalse(first['complete'])
        r.advance(3*R.MS)
        final = r.terminal_summary(require_complete=True)
        self.assertTrue(final['complete'])
        self.assertEqual(final['classes']['E2']['expired_undelivered'], 1)

    def test_horizon_cannot_hide_unelapsed_original_deadline(self):
        r = old.runtime(3)
        inject(r, generation=2*R.MS, available=2*R.MS)
        r.advance(3*R.MS)
        with self.assertRaisesRegex(ValueError, 'incomplete_original_deadline_horizon'):
            r.terminal_summary(require_complete=True)
        self.assertEqual(r.terminal_summary()['classes']['E2']['pending'], 1)

    def test_timely_complete_message_and_qualification_remain_distinct(self):
        r = old.runtime()
        inject(r)
        g = full()
        r.issue(g, assembly=point(g.interval[0]))
        r.advance(3*R.MS)
        final = r.terminal_summary(require_complete=True)
        self.assertEqual(final['classes']['E2']['timely'], 1)
        self.assertFalse(final['qualification']['full_business_comparison_ready'])
        self.assertFalse(final['qualification']['legacy_predictors_qualified'])


if __name__ == '__main__':
    unittest.main()
