"""Hand-built contract/information checks, not a business performance sample."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from r20_6g_tsn.research import standard_nr_kj1_causal_contract_v1 as C

R = C.R


def law(delay=0, lead=0):
    return C.TimingLaw(delays={c: delay for c in C.CLASSES}, assembly_lead_ticks=lead,
                      evidence_kind='technical_fixture', reference='synthetic boundary check; not a measured delay')


def runtime(timing=None, ms=3, **kwargs):
    return C.CausalContractRuntime(law=law() if timing is None else timing,
        horizon_end_tick=ms*R.MS, gateway_policy='causal_fifo', mode='IDEAL_STRUCTURE', **kwargs)


def source(token='private-A', ue=5, cls='E2', generation=0):
    return C.SourceMessage(ue, cls, generation, token, bytes(range(20)))


def full(name='full', epoch=0, pid=1, ndi=0):
    return R.Grant(name, 5, epoch, 1, 4, 24, 12, pid, ndi, epoch, 'first', 1)


def gateway(specs):
    g = C.CausalFifoGateway()
    for token, key, arrival in specs:
        g.bind_decoded(token, (key, 4, 0), 20)
        g.add(SimpleNamespace(message_id=token), arrival)
    return g


class CausalContractTests(unittest.TestCase):
    def test_no_default_or_fake_measurement_timing(self):
        with self.assertRaises(TypeError):
            C.TimingLaw()
        for delays, lead, kind in (({'E2': 0}, 0, 'technical_fixture'),
                                  ({c: True for c in C.CLASSES}, 0, 'technical_fixture'),
                                  ({c: -1 for c in C.CLASSES}, 0, 'technical_fixture'),
                                  ({c: 0 for c in C.CLASSES}, 0, 'measurement'),
                                  ({c: 0 for c in C.CLASSES}, R.MS, 'conditional_analysis')):
            with self.subTest(delays=delays, lead=lead, kind=kind), self.assertRaises(ValueError):
                C.TimingLaw(delays=delays, assembly_lead_ticks=lead, evidence_kind=kind, reference='check')

    def test_law_copies_input_and_has_stable_identity(self):
        d = {c: 100 for c in C.CLASSES}
        a = C.TimingLaw(delays=d, assembly_lead_ticks=50, evidence_kind='conditional_analysis', reference='family')
        b = C.TimingLaw(delays=dict(reversed(list(d.items()))), assembly_lead_ticks=50,
                        evidence_kind='conditional_analysis', reference='family')
        self.assertEqual(a.digest, b.digest)
        d['E2'] = 10000
        exported = a.export(); exported['delays']['E2'] = 20000
        self.assertEqual(a.availability('E2', 0).tick, 100)

    def test_all_five_classes_and_every_CG_share_one_law(self):
        values = dict(zip(C.CLASSES, (11, 22, 33, 44, 55)))
        timing = C.TimingLaw(delays=values, assembly_lead_ticks=123,
                            evidence_kind='technical_fixture', reference='five-class test')
        r = runtime(timing, ms=4)
        rows = [source('A0', 0, 'A0'), source('A1', 1, 'A1', R.MS),
                source('B0', 2, 'B0'), source('B1', 3, 'B1', 2*R.MS), source()]
        r.register_sources(rows)
        for s in rows:
            self.assertEqual(r._availability[s.token].tick, s.generation_tick+values[s.class_id])
            self.assertEqual(r._messages[s.token].deadline_tick, s.deadline_tick)
        for e in range(4):
            for _, cls, _ in R.periodic_owner(e):
                self.assertEqual(r._assembly_plans[f'CG:{e}:{cls}'].tick, R.span(e, 1, 2)[0]-123)
        r.advance(4*R.MS)
        self.assertTrue(r.terminal_summary(require_complete=True)['complete'])

    def test_application_release_has_no_extra_N2_wait(self):
        r = runtime(law(delay=7))
        r.register_sources([source()]); r.advance(6)
        self.assertNotIn(5, r._ues)
        r.advance(7)
        self.assertEqual(r._ues[5].buffer_bytes()[1], 23)
        self.assertEqual(r._ues[5].queues[1][0].generation_tick, 0)

    def test_source_batch_rejection_is_atomic(self):
        r = runtime()
        with self.assertRaisesRegex(ValueError, 'one_event_per_UE'):
            r.register_sources([source(), source('other', generation=R.MS)])
        self.assertFalse(r._messages)
        with self.assertRaisesRegex(ValueError, 'source_outside_horizon'):
            r.register_sources([source(), source('other', ue=6, generation=3*R.MS)])
        self.assertFalse(r._messages)
        r.register_sources([source()])
        with self.assertRaisesRegex(ValueError, 'duplicate_source'):
            r.register_sources([source()])
        self.assertEqual(len(r._messages), 1)

    def test_source_grid_and_payload_are_explicit(self):
        with self.assertRaisesRegex(ValueError, 'source_grid'):
            source(generation=1)
        data = bytearray(range(20))
        s = C.SourceMessage(5, 'E2', 0, 'x', data)
        data[0] = 255
        self.assertEqual(s.application[0], 0)
        with self.assertRaises(ValueError):
            C.SourceMessage(True, 'E2', 0, 'x', bytes(20))

    def test_no_per_message_or_per_grant_timing_override(self):
        r = runtime()
        with self.assertRaisesRegex(ValueError, 'per_message_timing_override'):
            r.inject_message(5, 'E2', 0, 'x', availability=V3_POINT)
        with self.assertRaises(TypeError):
            r.issue(full(), assembly=V3_POINT)
        self.assertEqual(r.costs['DCI'], 0)

    def test_release_at_assembly_included_one_tick_later_excluded(self):
        cutoff = full().interval[0]-100
        for delay, expected in ((cutoff, True), (cutoff+1, False)):
            with self.subTest(delay=delay):
                r = runtime(law(delay, 100)); r.register_sources([source()])
                r.issue(full()); r.advance(R.MS)
                self.assertEqual(r._assembled['full'].pdu is not None, expected)

    def test_late_availability_does_not_move_original_deadline(self):
        r = runtime(law(2*R.MS+1)); r.register_sources([source()])
        r.advance(3*R.MS)
        row = r.terminal_summary(require_complete=True)['classes']['E2']
        self.assertEqual((row['generated'], row['expired_undelivered'], row['timely']), (1, 1, 0))
        self.assertEqual(r._messages['private-A'].deadline_tick, 2*R.MS)

    def test_N2_and_assembly_validity_reject_before_charging(self):
        r = runtime()
        early = R.Grant('bad', 5, 0, 0, 3, 36, 12, 1, 0, 0, 'first', 0)
        with self.assertRaisesRegex(ValueError, 'N2_not_ready'):
            r.issue(early)
        self.assertEqual(r.costs['DCI'], 0)
        r = runtime(law(0, 17000))
        late_control = replace(full(), occasion='late')
        with self.assertRaisesRegex(ValueError, 'assembly_outside_grant'):
            r.issue(late_control)
        self.assertEqual(r.costs['DCI'], 0)

    def test_retransmission_preserves_bytes_and_single_gateway_delivery(self):
        r = runtime(law(0, 100)); r.register_sources([source()])
        r.issue(full()); r.advance(R.MS)
        r.issue(full('retry', epoch=1), mode='retx'); r.advance(3*R.MS)
        self.assertEqual(r._assembled['full'].pdu.raw, r._assembled['retry'].pdu.raw)
        self.assertEqual(len(r._cqf.service_log), 1)
        self.assertEqual(len(r.validation()['deliveries']), 1)

    def test_gateway_never_reads_private_timestamps_or_payload_metadata(self):
        class OpaqueSpec:
            message_id = 'opaque'
            def __getattr__(self, key):
                raise AssertionError('private metadata access: '+key)
        g = C.CausalFifoGateway(); g.bind_decoded('opaque', (5, 4, 0), 20)
        g.add(OpaqueSpec(), 0); g.advance_to(2*g.cycle)
        self.assertEqual(g.deliveries, {'opaque': 2*g.cycle})

    def test_gateway_ties_and_overflow_ignore_token_names_and_registration_order(self):
        a = gateway([(f'private-birth-{i}', i, 0) for i in range(49)])
        b = gateway([(f'unrelated-{i}', i, 0) for i in reversed(range(49))])
        a.advance_to(2*a.cycle); b.advance_to(2*b.cycle)
        self.assertEqual(a.service_log, b.service_log)
        self.assertEqual([key for key, _, _ in a.service_log[:3]], [(0,4,0), (1,4,0), (2,4,0)])
        self.assertEqual(list(a.dropped), ['private-birth-48'])
        self.assertEqual(list(b.dropped), ['unrelated-48'])

    def test_gateway_strict_boundary_and_no_free_private_deadline_pruning(self):
        cycle = C.CQF_ADAPTER['tsn_adapter']['cycle_ticks']
        g = gateway([('before', 0, cycle-1), ('on', 1, cycle)])
        g.advance_to(3*cycle)
        self.assertEqual(g.deliveries, {'before': 2*cycle, 'on': 3*cycle})
        # Deadlines supplied on evaluator objects cannot reorder or erase old frames.
        g = C.CausalFifoGateway()
        for i in range(4):
            token = str(i); g.bind_decoded(token, (i,4,0), 20)
            g.add(SimpleNamespace(message_id=token, deadline_tick=0, generation_tick=-10), 0)
        g.advance_to(3*cycle)
        self.assertEqual(len(g.deliveries), 4)
        self.assertFalse(g.dropped)
        self.assertEqual(g.deliveries['3'], 3*cycle)

    def test_gateway_advance_granularity_and_duplicate_guard(self):
        rows = [(str(i), i, 100) for i in range(12)]
        a, b = gateway(rows), gateway(rows)
        a.advance_to(6*a.cycle)
        for t in range(100, 6*b.cycle, 117):
            b.advance_to(t)
        b.advance_to(6*b.cycle)
        self.assertEqual(a.service_log, b.service_log)
        with self.assertRaisesRegex(ValueError, 'duplicate_gateway'):
            a.add(SimpleNamespace(message_id='0'), 6*a.cycle)
        with self.assertRaisesRegex(ValueError, 'actual_complete_decode'):
            a.add(SimpleNamespace(message_id='unknown'), 6*a.cycle)

    def test_two_private_births_same_public_world_and_FIFO_service(self):
        observations, finishes, rows = [], [], []
        for generation in (0, R.MS):
            r = runtime(); r.register_sources([source(generation=generation)])
            r.advance(R.MS)
            port = C.ControllerPort(r)
            observations.append(port.observation())
            grant = replace(full(epoch=1), symbol=7, rb=36)
            port.submit(grant)
            r.advance(2*R.MS)
            self.assertFalse(r.validation()['deliveries'])  # Future planned finish is not scored.
            r.advance(3*R.MS)
            finishes.append(r.validation()['deliveries'])
            rows.append(r.terminal_summary(require_complete=True)['classes']['E2'])
        self.assertEqual(observations[0], observations[1])
        self.assertEqual(finishes[0], finishes[1])
        self.assertEqual(finishes[0]['private-A'], 65280)
        self.assertEqual((rows[0]['late'], rows[0]['timely']), (1, 0))
        self.assertEqual((rows[1]['late'], rows[1]['timely']), (0, 1))

    def test_public_feedback_is_strictly_causal_and_detached(self):
        r = runtime(); r.register_sources([source()]); port = C.ControllerPort(r)
        port.submit(full())
        ready = full().interval[1]+R.DECODE
        r.advance(ready)
        self.assertFalse(any(x.get('grant_id') == 'full' for _,x in port.observation()['feedback']))
        r.advance(ready+1)
        view = port.observation()
        target = next(x for _,x in view['feedback'] if x.get('grant_id') == 'full')
        target['bsr'][0]['lower_bytes'] = 9999
        self.assertNotEqual(view, port.observation())
        self.assertNotIn('private-A', repr(port.observation()))
        self.assertNotIn('gateway_queue', port.observation())

    def test_common_policy_port_and_legacy_model_rejection(self):
        class Policy:
            model_identity = C.IDENTITY
            def decide(self, view, model):
                assert model.identity == view['identity'] == self.model_identity
                return full()
        a, b = runtime(), runtime()
        a.register_sources([source()]); b.register_sources([])
        pa, pb = C.ControllerPort(a), C.ControllerPort(b)
        self.assertEqual(pa.decide(Policy()), pb.decide(Policy()))
        class Legacy(Policy):
            model_identity = 'OLD_PREP_POSTERIOR'
        with self.assertRaisesRegex(ValueError, 'legacy_or_unbound'):
            pa.decide(Legacy())
        self.assertEqual(a.costs['DCI'], 1)
        with self.assertRaisesRegex(ValueError, 'actual_DCI_start'):
            pb.submit(full('future', epoch=1))

    def test_shared_prediction_uses_law_not_hidden_birth_or_legacy_PREP(self):
        early = R.Grant('pregrant', 5, 1, 0, 3, 36, 12, 1, 0, 0, 'late', 2)
        for delay, expected in ((0, True), (4000, False)):
            with self.subTest(delay=delay):
                timing = law(delay, 100)
                model = C.PublicTimingModel(timing)
                row = model.birth_hypothesis(class_id='E2', generation_tick=R.MS, grant=early)
                self.assertEqual(row['hypothetical_availability'], R.MS+delay)
                self.assertEqual(row['assembly_tick'], early.interval[0]-100)
                self.assertEqual(row['possibly_timely'], expected)
                self.assertFalse(row['guaranteed_delivery'])
                self.assertFalse(row['inferred_birth'])
                self.assertEqual(row['original_deadline_tick'], 3*R.MS)

    def test_new_law_and_gateway_do_not_claim_field_or_business_validation(self):
        r = runtime()
        q = r.qualification()
        self.assertTrue(q['complete_parametric_timing_law'])
        self.assertFalse(q['gateway_needs_private_deadlines'])
        self.assertFalse(q['field_timing_calibrated'])
        self.assertFalse(q['full_business_comparison_ready'])
        with self.assertRaisesRegex(ValueError, 'source_registration_after'):
            r.advance(0); r.register_sources([source()])

    def test_small_report_grant_cannot_be_predicted_as_full_message_delivery(self):
        model = C.PublicTimingModel(law())
        grant = replace(full(), width=2)
        row = model.birth_hypothesis(class_id='E2', generation_tick=0, grant=grant)
        self.assertTrue(row['ready_for_new_data'])
        self.assertFalse(row['fresh_complete_message_fits'])
        self.assertFalse(row['possibly_timely'])
        self.assertIsNone(row['earliest_empty_gateway_completion'])

    def test_common_policy_port_carries_retransmission_RV(self):
        class Policy:
            model_identity = C.IDENTITY
            def decide(self, view, model):
                if view['tick'] == 0:
                    return C.GrantDecision(full())
                return C.GrantDecision(full('retry', epoch=1), mode='retx', rv=2)
        r = runtime(law(0, 100)); r.register_sources([source()])
        port = C.ControllerPort(r)
        port.decide(Policy()); r.advance(R.MS)
        port.decide(Policy()); r.advance(3*R.MS)
        self.assertEqual(r._issued['retry'][1:3], ('retx', 2))
        self.assertEqual(r._assembled['full'].pdu.raw, r._assembled['retry'].pdu.raw)
        self.assertEqual(len(r.validation()['deliveries']), 1)

    def test_legacy_commit_adapter_cannot_supply_unbound_assembly(self):
        r = runtime()
        with self.assertRaisesRegex(ValueError, 'legacy_action_adapter_unqualified'):
            r.commit_action(SimpleNamespace(kind='grant'), assembly=V3_POINT)
        self.assertEqual(r.costs['DCI'], 0)


V3_POINT = C.V3.TimingPoint(0, 'technical_fixture', 'manual overrides must be refused')


if __name__ == '__main__':
    unittest.main()
