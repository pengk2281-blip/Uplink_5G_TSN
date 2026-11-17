"""Deterministic format and cross-layer checks; no source tape or learner run."""
import copy
from dataclasses import asdict, replace
from itertools import product
import unittest
from unittest.mock import patch

from r20_6g_tsn.research import standard_nr_kj1_padding_bsr_v1 as W
from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as N
from r20_6g_tsn.tests import test_standard_nr_kj1_scenario_contract_v2 as fixtures

B, R, Q = W.B, W.R, N.Q
EVIDENCE = {}


def queued(cls, offsets=(-1, 0), pending=True):
    ue = cls(5, 0, skip_empty=True)
    for lcg, offset in enumerate(offsets):
        if offset < 0:
            continue
        ue.enqueue(bytes(range(20)), lcg=lcg, token=f'sdu-{lcg}',
                   generation_tick=0, deadline_tick=10*R.MS)
        sdu = ue.queues[lcg][0]
        sdu.offset = offset
        if offset:
            sdu.um_sn = 0
    if not pending:
        ue.bsr_pending = ue.sr_pending = False
        ue.bsr_reason = None
    return ue


def sdu_parts(pdu):
    return tuple((part.lcid, part.payload) for part in B.parse_mac(pdu.raw)
                 if part.kind == 'sdu')


def technical_runtime(cls=W.ScenarioRuntime, **kwargs):
    return cls(endpoints=fixtures.endpoints(timer=None), law=fixtures.law(),
               horizon_end_tick=6*R.MS, gateway_policy='causal_fifo', **kwargs)


class PaddingBsrTests(unittest.TestCase):
    def test_predecessor_counterexample_and_zero_field_long_correction(self):
        output = []
        for cls in (B.UeBearer, W.PaddingBsrBearer):
            ue = queued(cls)
            report = ue.apply_grant(1, 0, 0, 5, 0)
            data = ue.apply_grant(1, 1, 0, 32, 1)
            output.append((report, data))
        self.assertEqual(output[0][0], output[1][0])
        old, new = output[0][1], output[1][1]
        self.assertEqual([p.kind for p in B.parse_mac(old.raw)], ['sdu', 'short_bsr', 'padding'])
        self.assertEqual([p.kind for p in B.parse_mac(new.raw)], ['sdu', 'long_bsr', 'padding'])
        self.assertEqual(B.parse_mac(new.raw)[1].payload, b'\0')
        self.assertEqual(sdu_parts(old), sdu_parts(new))
        self.assertEqual(len(new.raw), 32)
        EVIDENCE['counterexample'] = dict(old_hex=old.raw.hex(), new_hex=new.raw.hex(),
            old_bsr=B.public_bsr(B.parse_mac(old.raw)), new_bsr=B.public_bsr(B.parse_mac(new.raw)),
            data_bytes_equal=True, unchanged_TBS=32)

    def test_regular_and_periodic_bsr_keep_precedence(self):
        for offsets, reason, tbs in product(((-1,0),(0,0)), ('regular','periodic','retx'), (5,32)):
            a, b = queued(B.UeBearer, offsets), queued(W.PaddingBsrBearer, offsets)
            a.bsr_reason = b.bsr_reason = reason
            self.assertEqual(a.apply_grant(1,0,0,tbs,0), b.apply_grant(1,0,0,tbs,0))

    def test_padding_budget_all_offsets_and_two_lcgs(self):
        checked = changed = positive_changed = skipped = 0
        # -1 denotes an empty LCG; 0..22 cover every possible 23-byte head-SDU
        # offset. These are byte-state fixtures, not sampled business sources.
        for off0, off1, tbs, pending in product(range(-1,23), range(-1,23), (5,32), (False,True)):
            a = queued(B.UeBearer, (off0,off1), pending)
            b = queued(W.PaddingBsrBearer, (off0,off1), pending)
            old, new = a.apply_grant(1,0,0,tbs,0), b.apply_grant(1,0,0,tbs,0)
            checked += 1
            self.assertEqual(old is None, new is None)
            self.assertEqual(a.queues, b.queues)
            self.assertEqual(a.buffer_bytes(), b.buffer_bytes())
            self.assertEqual((a.bsr_pending,a.sr_pending,a.bsr_reason),
                             (b.bsr_pending,b.sr_pending,b.bsr_reason))
            if old is None:
                skipped += 1
                continue
            self.assertEqual(sdu_parts(old), sdu_parts(new))
            self.assertEqual(replace(old,raw=b''), replace(new,raw=b''))
            self.assertEqual(len(new.raw), tbs)
            if pending:
                self.assertEqual(old.raw, new.raw)
                continue
            parts = B.parse_mac(new.raw)
            budget = tbs-sum(2+len(p.payload) for p in parts if p.kind=='sdu')
            active = sum(v>0 for v in b.buffer_bytes().values())
            bsrs = [p for p in parts if 'bsr' in p.kind]
            if budget >= 3+active:
                self.assertEqual(bsrs[0].kind, 'long_bsr')
            elif budget >= 2:
                expected = ('short_bsr' if active<=1 else
                            'short_truncated_bsr' if budget==2 else 'long_truncated_bsr')
                self.assertEqual(bsrs[0].kind, expected)
            else:
                self.assertFalse(bsrs)
            if old.raw != new.raw:
                changed += 1
                positive_changed += int(any(b.buffer_bytes().values()))
                # Correct format changes BSR resolution, never a positive
                # demand into zero demand or vice versa for a reported LCG.
                old_positive = {x['lcg'] for x in B.public_bsr(B.parse_mac(old.raw)) if x['lower_bytes']>0}
                new_positive = {x['lcg'] for x in B.public_bsr(parts) if x['lower_bytes']>0}
                self.assertEqual(old_positive, new_positive)
        self.assertGreater(changed, 0)
        self.assertGreater(positive_changed, 0)
        EVIDENCE['offset_matrix'] = dict(cases=checked, raw_changed=changed,
            changed_with_remaining_data=positive_changed, skipped=skipped,
            SDU_allocation_and_transmit_presence_equal=True)

    def test_harq_retransmission_retains_corrected_bytes(self):
        ue = queued(W.PaddingBsrBearer)
        ue.apply_grant(1,0,0,5,0)
        original = ue.apply_grant(1,1,0,32,1)
        retry = ue.apply_grant(1,1,2,32,2)
        self.assertEqual(original.raw, retry.raw)
        self.assertEqual(retry.rv, 2)
        with self.assertRaises(B.BearerError):
            ue.apply_grant(1,1,3,5,3)
        rx = W.S.C.V3.RxBearer(5*R.MS)
        rx.register(5,4,0,'fixture',0,2*R.MS)
        self.assertEqual(len(rx.receive(5,1,1,original,True,3).private_completed),1)
        duplicate = rx.receive(5,1,1,retry,True,4)
        self.assertTrue(duplicate.public['duplicate_HARQ'])
        self.assertFalse(duplicate.private_completed)

    def test_empty_skip_and_paid_reservation_are_preserved(self):
        r = technical_runtime(mode='IDEAL_STRUCTURE')
        r.register_sources([])
        r.issue(fixtures.full('empty',ue=9))
        r.advance(R.MS)
        self.assertIsNone(r._assembled['empty'].pdu)
        self.assertEqual(r.costs['DG_reserved_PRB_symbols'],24)
        self.assertEqual(r.costs['DCI'],1)

    def test_capacity_clone_uses_new_codec_without_owner_alias(self):
        r = technical_runtime(mode='IDEAL_STRUCTURE')
        r.register_sources([fixtures.source()])
        r.advance(0)
        local = r._ue(5)
        clone = local.capacity_clone()
        self.assertIsInstance(clone,W.PaddingBsrBearer)
        clone.apply_grant(1,0,0,5,0)
        data = clone.apply_grant(1,1,0,32,1)
        self.assertEqual(B.parse_mac(data.raw)[1].kind,'long_bsr')
        self.assertEqual(local.buffer_bytes()[1],23)

    def test_actual_runtime_new_bytes_same_endpoint(self):
        runs = []
        for cls in (W.S.ScenarioRuntime,W.ScenarioRuntime):
            r = technical_runtime(cls,mode='IDEAL_STRUCTURE')
            r.register_sources([fixtures.source(generation=R.MS)])
            report = R.Grant('report',5,1,0,3,36,2,1,0,0,'late',2)
            r.issue(report)
            r.advance(R.MS+8000)
            data = R.Grant('data',5,1,1,4,24,12,1,1,1,'middle',1)
            r.issue(data)
            r.advance(4*R.MS)
            runs.append(r)
        old,new = runs
        self.assertNotEqual(old._assembled['data'].pdu.raw,new._assembled['data'].pdu.raw)
        self.assertEqual(old.validation(),new.validation())
        self.assertTrue(new.validation()['deliveries'])
        self.assertEqual(old.trace,new.trace)
        EVIDENCE['runtime_endpoint'] = dict(deliveries=new.validation()['deliveries'],
            changed_actual_PDU=True, resource_cost_and_endpoint_equal=True)

    def test_no_live_runtime_or_old_checkpoint_silent_migration(self):
        e = Q.LearningEpisode([],phase=0,horizon=4*R.MS,scope='technical_subset')
        with self.assertRaises(ValueError):
            N.LearningEpisode.restore_bytes(e.checkpoint_bytes())
        e.runtime.advance(0)
        with self.assertRaises(ValueError):
            W.promote_fresh_runtime(e.runtime,N.IndexedScenarioRuntime)

    def test_synthetic_common_rule_and_learning_entry(self):
        rows = tuple(W.S.C.SourceMessage(u,c,g*R.MS,f'{u}:{c}',bytes(range(20)))
                     for u,c,g in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(5,'E2',1),(6,'E2',1)))
        menu_pairs = raw_changes = 0
        for phase in (0,1920):
            old = Q.LearningEpisode(rows,phase=phase,horizon=6*R.MS,scope='technical_subset')
            new = N.LearningEpisode(rows,phase=phase,horizon=6*R.MS,scope='technical_subset')
            while not old.complete:
                if old.index < len(old.points) and old.index > 0:
                    for use_vq in (False,True):
                        a,ma,sa,ca = Q.build_menu(old.public,use_vq=use_vq)
                        b,mb,sb,cb = N.build_menu(new.public,use_vq=use_vq)
                        self.assertEqual(tuple(a),tuple(b))
                        self.assertTrue(ma.features.equal(mb.features))
                        self.assertEqual((sa,ca),(sb,cb))
                        menu_pairs += 1
                old.step();new.step()
                self.assertEqual(old.grant_log,new.grant_log)
                self.assertEqual(old.journal,new.journal)
            self.assertEqual(old.result()['summary']['classes'],new.result()['summary']['classes'])
            self.assertEqual(old.public.request_debt.snapshot(),new.public.request_debt.snapshot())
            for key,a in old.runtime._assembled.items():
                b = new.runtime._assembled[key]
                raw_changes += int(a.pdu is not None and a.pdu.raw != b.pdu.raw)
            restored = N.LearningEpisode.restore_bytes(new.checkpoint_bytes())
            self.assertEqual(restored.result()['summary']['classes'],new.result()['summary']['classes'])
            common = N.CommonEpisode(rows,phase=phase,policy='DEADLINE',horizon=6*R.MS,scope='technical_subset')
            while not common.complete: common.step()
            self.assertEqual(common.grant_log,new.grant_log)
            self.assertEqual(common.journal,new.journal)
        EVIDENCE['synthetic_bridge'] = dict(phases=[0,1920],messages_per_fixture=len(rows),
            menu_pairs=menu_pairs,raw_changes=raw_changes,learner_inference_calls=0,
            updates=0,full_business_episodes=0)

    def test_changed_feedback_reaches_both_arm_menus(self):
        class ReportThenData:
            def __init__(self):
                self.menus = []

            def choose(self, public):
                options = None
                for use_vq in (False,True):
                    options, menu, stamp, scope = Q.build_menu(public,use_vq=use_vq)
                    self.menus.append((stamp,scope,tuple(options),menu.features.tolist(),
                                       list(menu.counts)))
                if len(options)==1:
                    return options[0]
                seen = {g.ue for g in public.grants.values()}
                for ue in public.candidates():
                    width = 12 if ue in seen else 2
                    for g in options:
                        if g is not None and g.ue==ue and g.width==width:
                            return g
                return None

        row = fixtures.source(ue=5,generation=R.MS)
        changes = menus = 0
        for phase in (0,1920):
            a = Q.LearningEpisode([row],phase=phase,horizon=6*R.MS,scope='technical_subset')
            b = N.LearningEpisode([row],phase=phase,horizon=6*R.MS,scope='technical_subset')
            a.policy,b.policy = ReportThenData(),ReportThenData()
            while not a.complete:
                a.step();b.step()
            self.assertEqual(a.policy.menus,b.policy.menus)
            self.assertEqual(a.grant_log,b.grant_log)
            self.assertEqual(a.journal,b.journal)
            self.assertEqual(a.public.request_debt.snapshot(),b.public.request_debt.snapshot())
            menus += len(a.policy.menus)
            for key,original in a.runtime._assembled.items():
                corrected = b.runtime._assembled[key]
                changes += int(original.pdu is not None and original.pdu.raw!=corrected.pdu.raw)
            self.assertNotEqual(a.runtime._public,b.runtime._public)
        self.assertGreater(changes,0,'the changed branch must actually execute')
        EVIDENCE['changed_feedback_bridge'] = dict(changed_PDUs=changes,
            compared_actual_decision_menus=menus,both_VQ_arms=True,
            choices_resources_endpoints_equal=True,synthetic_sources_per_fixture=1,
            trained_policy_or_checkpoint_used=False)


class AdditionalBoundaryTests(unittest.TestCase):
    def test_registered_frequency_and_time_assignments_are_encodable(self):
        law,endpoint = Q.M.binding(scope='technical_subset')
        public = Q.M.PublicState(law,endpoint,22*R.MS)
        shapes,tdra = set(),set()
        for tick in Q.M.control_points(20*R.MS):
            public.tick = tick
            for row in public.rows():
                epoch,slot,symbol,rb,width,de,occasion,k2 = row
                shapes.add((slot,symbol,rb,width))
                tdra.add((k2,symbol,2))
                riv = 48*(width-1)+rb
                self.assertLess(riv,48*49//2)
                self.assertEqual(divmod(riv,48),(width-1,rb))
                sliv = 14+symbol  # L=2 is in the first branch of the SLIV rule.
                self.assertLess(sliv,128)
        self.assertLessEqual(len(tdra),16)
        EVIDENCE['DCI_representability'] = dict(shapes=len(shapes),
            TDRA_rows=len(tdra),TDRA=sorted(tdra),frequency_assignment_bits=11,
            scope='Fixed directory arithmetic only; no RRC signalling or RF conformance claim')

    def test_bsr_quantization_all_table_edges(self):
        checked = 0
        for bits,limits in ((5,B.SHORT_LIMITS),(8,B.LONG_LIMITS)):
            for value in sorted({max(0,v+d) for v in limits for d in (-1,0,1)}):
                lo,hi = B.bsr_range(B.bsr_index(value,bits),bits)
                self.assertLessEqual(lo,value)
                self.assertTrue(hi is None or value<=hi)
                checked += 1
        with self.assertRaises(B.BearerError): B.bsr_range(255,8)
        EVIDENCE['bsr_table_edge_values'] = checked

    def test_rlc_reorder_duplicate_and_gap_expiry(self):
        data = bytes(range(23))
        pieces = [B.UmPdu(1,0,0,data[:2]).encode(),
                  B.UmPdu(3,0,2,data[2:8]).encode(),
                  B.UmPdu(2,0,8,data[8:]).encode()]
        for order in ((0,1,2),(2,0,1),(1,2,0),(2,1,0)):
            rx = W.S.C.V3.RlcUmRx(20)
            completed = []
            for now,index in enumerate(order):
                for _ in range(2):
                    output = rx.receive(pieces[index],now)
                    if output is not None: completed.append(output)
            self.assertEqual(completed,[data])
        rx = W.S.C.V3.RlcUmRx(20)
        rx.receive(pieces[2],0)
        self.assertEqual(rx.timer_deadline,20)
        rx.advance(20)
        self.assertIsNone(rx.receive(pieces[0],20))

    def test_pdcp_zero_timer_and_infinite_timer(self):
        immediate = W.S.PdcpOutOfOrderWindow(0)
        infinite = W.S.PdcpOutOfOrderWindow(None)
        self.assertTrue(immediate.receive(1,0))
        self.assertFalse(immediate.receive(0,0))
        self.assertTrue(infinite.receive(1,0))
        self.assertTrue(infinite.receive(0,1))
        self.assertFalse(infinite.receive(1,2))


class SuccessorScenarioRegression(fixtures.ScenarioContractTests):
    def setUp(self):
        def corrected_runtime(*,phase=0,ms=3,timing=None,scope='technical_subset',
                              mode='IDEAL_STRUCTURE',outcomes=None):
            return W.ScenarioRuntime(endpoints=fixtures.endpoints(phase,scope),
                law=fixtures.law() if timing is None else timing,
                horizon_end_tick=ms*R.MS,gateway_policy='causal_fifo',
                mode=mode,outcomes=outcomes)
        self.runtime_patch = patch.object(fixtures,'runtime',corrected_runtime)
        self.runtime_patch.start()
        self.addCleanup(self.runtime_patch.stop)


if __name__ == '__main__':
    unittest.main()
