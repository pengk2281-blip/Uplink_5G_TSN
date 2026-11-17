"""Layer and cross-layer coverage, finite deterministic fixtures only."""
import copy
from dataclasses import replace
from fractions import Fraction
from itertools import permutations, product
import unittest
from unittest.mock import patch

from r20_6g_tsn.tests import test_standard_nr_kj1_explicit_timing_v1 as old
from r20_6g_tsn.tests import test_standard_nr_kj1_explicit_timing_v2 as tests2
from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v3 as V3
from r20_6g_tsn.model.timebase import ms_to_ticks, ticks_to_ms

R, B, point, full, inject = V3.R, V3.B, old.point, old.full, old.inject


class TimingV3Tests(tests2.TimingV2Tests):
    # These V2 expectations conflict with the C-RNTI empty-buffer/NDI rules.
    # Replaced below by actual protocol behavior tests, not silently omitted.
    test_retx_label_cannot_create_missing_TB = None
    test_new_label_cannot_retransmit_same_NDI = None

    def setUp(self):
        self.runtime_patch = patch.object(old, 'ExplicitTimingRuntime', V3.ExplicitTimingRuntime)
        self.runtime_patch.start()
        self.addCleanup(self.runtime_patch.stop)

    def test_empty_C_RNTI_buffer_processes_retry_intent_as_new(self):
        r = old.runtime()
        inject(r, available=10000)
        first = full('empty')
        r.issue(first, assembly=point(first.control[1]))
        r.advance(R.MS)
        self.assertIsNone(r._assembled['empty'].pdu)
        retry = full('retry', epoch=1)
        r.issue(retry, assembly=point(retry.interval[0]), mode='retx')
        r.advance(2*R.MS)
        self.assertTrue(r._assembled['retry'].fresh)
        self.assertEqual(r._assembled['retry'].mode, 'new')
        self.assertEqual(r.validation()['deliveries'], {'private-event': 2*R.MS})
        self.assertEqual(r.costs['DCI'], 2)
        self.assertEqual(r.costs['DG_reserved_PRB_symbols'], 48)

    def test_same_NDI_nonempty_buffer_retransmits_despite_new_intent(self):
        r = old.runtime()
        inject(r)
        a, b = full('a'), full('b', epoch=1)
        r.issue(a, assembly=point(a.interval[0]))
        r.advance(R.MS)
        due = r._retx_bsr[5]
        r.issue(b, assembly=point(b.interval[0]), mode='new')
        r.advance(2*R.MS)
        self.assertEqual(r._assembled['a'].pdu.raw, r._assembled['b'].pdu.raw)
        self.assertFalse(r._assembled['b'].fresh)
        self.assertEqual(r._retx_bsr[5], due)
        received = next(x for _, x in r.public_records() if x.get('grant_id') == 'b')
        self.assertTrue(received['duplicate_HARQ'])
        self.assertEqual(len(r.validation()['deliveries']), 1)

    def test_toggled_NDI_replaces_old_TB_even_if_label_says_retry(self):
        r = old.runtime()
        inject(r)
        inject(r, token='second', generation=R.MS, available=R.MS)
        a, b = full('a'), full('b', epoch=1, ndi=1)
        r.issue(a, assembly=point(a.interval[0]))
        r.advance(R.MS)
        r.issue(b, assembly=point(b.interval[0]), mode='retx')
        r.advance(3*R.MS)
        self.assertTrue(r._assembled['b'].fresh)
        self.assertEqual(set(r.validation()['deliveries']), {'private-event', 'second'})

    def test_public_nested_feedback_is_detached(self):
        r = old.runtime()
        inject(r)
        g = full()
        r.issue(g, assembly=point(g.interval[0]))
        r.advance(R.MS)
        expected = copy.deepcopy(r.public_records())
        exported = r.public_records()
        row = next(x for _, x in exported if x.get('grant_id') == 'full')
        row['bsr'][0]['lower_bytes'] = 999999
        row['rlc'][0]['data_octets'] = -1
        self.assertEqual(r.public_records(), expected)

    def test_bad_payload_leaves_no_partial_source_registration(self):
        r = old.runtime()
        before = copy.deepcopy((r._messages, r._events, r._source_meta, r._availability))
        for payload in ('x'*20, [0]*20, None, bytes(19)):
            with self.subTest(payload=type(payload).__name__), self.assertRaises(ValueError):
                r.inject_message(5, 'E2', 0, 'bad', availability=point(0), application=payload)
            self.assertEqual((r._messages, r._events, r._source_meta, r._availability), before)
        data = bytearray(range(20))
        r.inject_message(5, 'E2', 0, 'ok', availability=point(0), application=data)
        data[0] = 255
        r.advance(0)
        self.assertEqual(r._ue(5).queues[1][0].data[3], 0)

    def test_execution_error_cannot_be_resumed_or_reported_complete(self):
        r = old.runtime(mode='EXPLICIT_TECHNICAL')
        inject(r)
        g = full()
        r.issue(g, assembly=point(g.interval[0]))
        with self.assertRaisesRegex(ValueError, 'technical_outcome_not_supplied'):
            r.advance(3*R.MS)
        summary = r.terminal_summary()
        self.assertFalse(summary['complete'])
        self.assertFalse(summary['qualification']['runtime_valid'])
        self.assertIsNone(summary['classes'])
        for action in (lambda: r.advance(3*R.MS), r.validation,
                       lambda: r.issue(full('next', epoch=1), assembly=point(R.MS+8000))):
            with self.assertRaisesRegex(ValueError, 'runtime_failed'):
                action()
        with self.assertRaisesRegex(ValueError, 'failed_runtime_not_complete'):
            r.terminal_summary(require_complete=True)

    def test_SR_scope_exit_also_invalidates_whole_run(self):
        r = old.runtime()
        inject(r)
        r.advance(0)
        r._sr_count[5] = 4
        with self.assertRaisesRegex(ValueError, 'unmodelled_RA'):
            r.advance(R.MS+3304)
        self.assertFalse(r.terminal_summary()['complete'])
        with self.assertRaisesRegex(ValueError, 'runtime_failed'):
            r.advance(3*R.MS)

    def test_bad_time_request_is_rejected_without_poisoning(self):
        r = old.runtime()
        for tick in (-1, True, 0.5, 4*R.MS):
            with self.assertRaises(ValueError):
                r.advance(tick)
        r.advance(0)
        self.assertTrue(r.qualification()['runtime_valid'])

    def test_grant_scalar_boundary_matrix_is_atomic(self):
        for field in ('epoch', 'slot', 'symbol', 'rb', 'width', 'dci_epoch', 'k2'):
            for value in (True, -1, 1.0):
                r = old.runtime()
                g = replace(full(), **{field:value})
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    r.issue(g, assembly=point(8000))
                self.assertEqual(r.costs['DCI'], 0)
                self.assertFalse(r.ledger.grants)

    def test_exact_tick_clock_and_slot_length(self):
        self.assertEqual(R.span(0, 0, 0, 14), (0, 15360))
        self.assertEqual(R.span(0, 1, 0, 14), (15360, 30720))
        for tick in (0, 1, 1096, 1112, 7124, 15360, 30720):
            self.assertEqual(ms_to_ticks(ticks_to_ms(tick)), tick)
        with self.assertRaises(ValueError):
            ms_to_ticks(Fraction(1, 61440))

    def test_directory_admission_matrix(self):
        prototype = old.runtime(4)
        shapes = set(prototype.ledger.late_shapes)
        shapes |= {(0,3,36,12)} | {(0,3,rb,2) for rb in range(36,48,2)}
        cases = 0
        for epoch, shape, occasion, k2 in product(range(3), sorted(shapes), ('first','middle','late'), (0,1,2)):
            slot, symbol, rb, width = shape
            dci_slot = 2*epoch+slot-k2
            if dci_slot < 0 or dci_slot % 2:
                continue
            dci_epoch = dci_slot//2
            r = old.runtime(4)
            g = R.Grant('matrix',5,epoch,slot,symbol,rb,width,1,0,dci_epoch,occasion,k2)
            cg_collision = any(max(rb,cg_rb)<min(rb+width,cg_rb+12)
                and max(g.interval[0],R.span(epoch,1,2)[0])<min(g.interval[1],R.span(epoch,1,2)[1])
                for _,_,cg_rb in R.periodic_owner(epoch))
            expected = not cg_collision and not (dci_epoch%20 == 0 and occasion == 'middle') and g.interval[0]-g.control[1] >= R.PREP
            try:
                r.issue(g, assembly=point(g.interval[0]))
                accepted = True
            except ValueError:
                accepted = False
            self.assertEqual(accepted, expected, (epoch,shape,occasion,k2))
            self.assertEqual(r.costs['DCI'], int(expected))
            cases += 1
        self.assertGreater(cases, 300)
        self.assertLess(cases, 2048)

    def test_eight_CCE_grants_then_ninth_rejects_atomically(self):
        r = old.runtime()
        shapes = [(1,4,rb,2) for rb in range(24,36,2)] + [(1,6,rb,2) for rb in (0,2,4)]
        for i,(sl,sy,rb,width) in enumerate(shapes):
            g = R.Grant(str(i),100+i,0,sl,sy,rb,width,1,0,0,'first',1)
            if i < 8:
                r.issue(g, assembly=point(g.interval[0]))
            else:
                with self.assertRaisesRegex(ValueError, 'CCE_exhausted'):
                    r.issue(g, assembly=point(g.interval[0]))
        self.assertEqual(r.costs['DCI'], 8)
        self.assertEqual(len(r.ledger.grants), 8)
        self.assertEqual(r.costs['CCE'], 16)

    def test_legal_disjoint_grants_admit_in_both_registration_orders(self):
        a = R.Grant('a',5,1,0,3,36,12,1,0,0,'late',2)
        b = full('b',epoch=1,pid=2)
        for order in permutations((a,b)):
            r = old.runtime()
            for g in order:
                r.issue(g,assembly=point(g.interval[0]))
            self.assertEqual(r.costs['DCI'],2)

    def test_hidden_application_times_do_not_change_identical_public_reception(self):
        results=[]
        for generation in (0, 1000):
            r=old.runtime()
            inject(r,generation=generation,available=8000,token='private-'+str(generation))
            g=full()
            r.issue(g,assembly=point(10000))
            r.advance(R.MS)
            results.append(r.public_records())
        self.assertEqual(*results)

    def test_event_stepping_does_not_change_model_results(self):
        runs=[]
        for stepped in (False,True):
            r=old.runtime()
            inject(r,available=8000)
            g=full()
            r.issue(g,assembly=point(10000))
            if stepped:
                for tick in (0,2208,7999,8000,10000,19760,23048,R.MS,2*R.MS):
                    r.advance(tick)
            r.advance(3*R.MS)
            runs.append((r.validation(),r.public_records(),r.terminal_summary()))
        self.assertEqual(*runs)

    def test_deadline_discard_does_not_flush_partially_submitted_SDU_or_HARQ(self):
        r=old.runtime()
        inject(r)
        report=R.Grant('report',5,0,1,4,24,2,1,0,0,'first',1)
        fragment=R.Grant('fragment',5,1,0,3,36,2,2,0,0,'late',2)
        for g in (report,fragment):
            r.issue(g,assembly=point(g.interval[0]))
        r.advance(2*R.MS)
        self.assertEqual(r._ue(5).buffer_bytes()[1],21)
        self.assertIn(2,r._ue(5).buffers)
        self.assertEqual(r.terminal_summary()['classes']['E2']['expired_undelivered'],1)


class BearerAndEndpointCoverage(unittest.TestCase):
    def test_BSR_quantization_table_boundaries(self):
        for bits,limits in ((5,B.SHORT_LIMITS),(8,B.LONG_LIMITS)):
            for i,limit in enumerate(limits):
                self.assertEqual(B.bsr_index(limit,bits),i)
                if i:
                    self.assertEqual(B.bsr_index(limits[i-1]+1,bits),i)
                for size in (limit,limit+1):
                    lo,hi=B.bsr_range(B.bsr_index(size,bits),bits)
                    self.assertLessEqual(lo,size)
                    self.assertTrue(hi is None or size<=hi)
        self.assertEqual(B.bsr_range(B.bsr_index(23,5),5),(21,28))
        self.assertEqual(B.bsr_range(B.bsr_index(23,8),8),(23,23))

    def test_mixed_LCG_byte_conservation_and_complete_message_matrix(self):
        for n0,n1,small_first in product(range(4),range(4),(False,True)):
            ue=B.UeBearer(5,0,skip_empty=True)
            rx=V3.RxBearer(5*R.MS)
            expected={}
            for group,n in ((0,n0),(1,n1)):
                for i in range(n):
                    token=f'{group}:{i}'
                    app=bytes([group*10+i])*20
                    lcid,sn=ue.enqueue(app,lcg=group,token=token,generation_tick=0,deadline_tick=R.MS)
                    rx.register(5,lcid,sn,token,0,R.MS)
                    expected[token]=app
            delivered={}
            consumed=0
            for step in range(24):
                tbs=5 if small_first and step%2==0 else 32
                ndi=step%2
                pdu=ue.build_new(1,ndi,tbs,step)
                if pdu is None:
                    if not any(ue.buffer_bytes().values()): break
                    continue
                self.assertEqual(len(pdu.raw),tbs)
                consumed+=sum(ref[4] for ref in pdu.private_refs)
                self.assertEqual(consumed+sum(ue.buffer_bytes().values()),23*len(expected))
                for report in B.public_bsr(B.parse_mac(pdu.raw)):
                    volume=ue.buffer_bytes()[report['lcg']]
                    self.assertLessEqual(report['lower_bytes'],volume)
                    self.assertTrue(report['upper_bytes'] is None or volume<=report['upper_bytes'])
                # Each generated PDU is a distinct TB even when PID cycles.
                rx.harq_seen.pop((5,1),None)
                result=rx.receive(5,1,ndi,pdu,True,step)
                for message in result.private_completed:
                    self.assertNotIn(message.token,delivered)
                    delivered[message.token]=message.application_bytes
                duplicate=rx.receive(5,1,ndi,pdu,True,step)
                self.assertTrue(duplicate.public['duplicate_HARQ'])
                self.assertFalse(duplicate.private_completed)
            self.assertEqual(delivered,expected,(n0,n1,small_first))

    def test_corrupt_MAC_or_UM_is_rejected(self):
        for raw in (bytes([0x80|63]),bytes([61]),bytes([62,2,3,1]),bytes([61,0,61,0])):
            with self.subTest(raw=raw),self.assertRaises(ValueError): B.parse_mac(raw)
        for raw in (b'\x01a',b'\x80\x00\x00a',b'\x80\x00'):
            with self.assertRaises(ValueError): B.parse_um(raw)

    def test_RLC_reordering_duplicates_and_missing_segment(self):
        data=bytes(range(23))
        segments=(B.UmPdu(1,0,0,data[:2]),B.UmPdu(3,0,2,data[2:7]),B.UmPdu(2,0,7,data[7:]))
        for order in permutations(segments):
            rx=V3.RlcUmRx(5*R.MS)
            complete=[]
            for i,pdu in enumerate(order):
                for _ in range(2):
                    result=rx.receive(pdu.encode(),i)
                    if result is not None: complete.append(result)
            self.assertEqual(complete,[data])
            self.assertIsNone(rx.timer_deadline)

    def test_RLC_timer_expiry_is_independent_of_advance_granularity(self):
        duration=5*R.MS
        receivers=[]
        for stepped in (False,True):
            rx=V3.RlcUmRx(duration)
            rx.receive(B.UmPdu(2,0,1,bytes(22)).encode(),0)
            rx.receive(B.UmPdu(2,2,1,bytes(22)).encode(),10)
            if stepped:
                rx.advance(duration)
                rx.advance(2*duration)
            rx.advance(2*duration+50)
            receivers.append((rx.highest,rx.next_reassembly,rx.parts,rx.timer_deadline,rx.discarded))
        self.assertEqual(*receivers)
        self.assertEqual(receivers[0][1],3)
        self.assertFalse(receivers[0][2])

    def test_RLC_timer_exact_boundary_and_zero_timer(self):
        duration=5*R.MS
        for tick,should_complete in ((duration-1,True),(duration,False)):
            rx=V3.RlcUmRx(duration)
            rx.receive(B.UmPdu(2,0,1,bytes(22)).encode(),0)
            result=rx.receive(B.UmPdu(1,0,0,b'\0').encode(),tick)
            self.assertEqual(result is not None,should_complete)
        rx=V3.RlcUmRx(0)
        rx.receive(B.UmPdu(2,0,1,bytes(22)).encode(),0)
        rx.advance(0)
        self.assertIsNone(rx.timer_deadline)
        self.assertFalse(rx.parts)

    def test_RLC_SN_wrap_within_window_and_PDCP_reuse_scope(self):
        rx=V3.RlcUmRx(5*R.MS)
        for sn in range(66):
            self.assertIsNone(rx.receive(B.UmPdu(1,sn%64,0,b'a').encode(),sn))
            self.assertEqual(rx.receive(B.UmPdu(2,sn%64,1,b'b').encode(),sn),b'ab')
        self.assertEqual(rx.next_reassembly,66)
        receiver=V3.RxBearer(5*R.MS)
        receiver.register(5,4,0,'first',0,R.MS)
        with self.assertRaisesRegex(ValueError,'private_PDCP_binding_reused'):
            receiver.register(5,4,0,'second',R.MS,2*R.MS)

    def test_CQF_strict_boundary_and_finite_overflow(self):
        cycle=3840
        for gateway,finish in ((0,2*cycle),(cycle-1,2*cycle),(cycle,3*cycle)):
            q=R.BoundedCqfFixture()
            q.add(R.spec('m',0,R.MS),gateway)
            q.core.advance_to(R.MS)
            self.assertEqual(q.core.deliveries['m'],finish)
        q=R.BoundedCqfFixture()
        for i in range(49): q.add(R.spec(f'{i:02d}',0,14*R.MS),0)
        self.assertEqual(len(q.core.pending),48)
        self.assertEqual(len(q.core.dropped),1)
        q.core.advance_to(14*R.MS)
        self.assertEqual(len(q.core.deliveries),48)
        self.assertFalse(set(q.core.deliveries)&set(q.core.dropped))
        counts={}
        for item in q.core.records:
            counts[item.service_boundary_tick]=counts.get(item.service_boundary_tick,0)+1
        self.assertTrue(all(n<=3 for n in counts.values()))


if __name__=='__main__':
    unittest.main()
