"""Boundary verification; no sampled traffic, full-business rollout or training."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from r20_6g_tsn.research import standard_nr_kj1_scenario_contract_v2 as S

C, R, B = S.C, S.R, S.B
EVIDENCE = {}


def endpoints(phase=0, scope='technical_subset', timer=2):
    return S.EndpointContract(source_scope=scope, initial_state='connected_empty_preconfigured',
        clock_model='single_reference_clock', gateway_phase_ticks=phase, completion_semantics='cycle_end_accounting',
        encapsulation='untagged_ethernet_record', pdcp_delivery='out_of_order',
        pdcp_reordering_ms=timer, reference='declared boundary fixture; not field calibration')


def law(delay=0, lead=0):
    return C.TimingLaw(delays={cls: delay for cls in C.CLASSES}, assembly_lead_ticks=lead,
        evidence_kind='technical_fixture', reference='synthetic timing boundary, not business defaults')


def runtime(*, phase=0, ms=3, timing=None, scope='technical_subset', mode='IDEAL_STRUCTURE', outcomes=None):
    return S.ScenarioRuntime(endpoints=endpoints(phase,scope), law=law() if timing is None else timing,
        horizon_end_tick=ms*R.MS, gateway_policy='causal_fifo', mode=mode, outcomes=outcomes)


def source(token='event', ue=5, cls='E2', generation=0):
    return C.SourceMessage(ue, cls, generation, token, bytes(range(20)))


def full(name='first', epoch=0, ue=5):
    return R.Grant(name,ue,epoch,1,4,24,12,1,0,epoch,'first',1)


def complete_fixture():
    # All events at 400ms are a schema fixture, NOT a random/representative tape.
    rows = [source('e'+str(ue),ue,generation=400*R.MS) for ue in range(10000)]
    rows.extend(source(cls+':'+str(epoch),ue,cls,epoch*R.MS)
        for cls,(ue,period,phase) in C.PERIODIC.items() for epoch in range(phase,1000,period))
    return tuple(rows)


class ScenarioContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.complete_rows = complete_fixture()

    def test_endpoint_choices_are_required_and_unmodelled_alternatives_rejected(self):
        with self.assertRaises(TypeError): S.EndpointContract()
        for field,value in [('gateway_phase_ticks',-1),('gateway_phase_ticks',S.CYCLE),
            ('gateway_phase_ticks',True),('pdcp_reordering_ms',3),('pdcp_reordering_ms',True),
            ('pdcp_delivery','in_order'),('encapsulation','UDP_IP'),
            ('completion_semantics','exact_last_bit'),
            ('initial_state','power_restoration_RA'),('clock_model','measured_jitter')]:
            with self.subTest(field=field,value=value), self.assertRaises(ValueError):
                replace(endpoints(), **{field:value})

    def test_complete_source_is_validated_without_business_execution(self):
        r=runtime(scope='complete_finite_burst',ms=1000)
        r.register_sources(self.complete_rows)
        self.assertEqual(len(r._messages),11500)
        self.assertEqual(r._source_receipt['counts'],S.EXPECTED_COUNTS)
        self.assertFalse(r._source_receipt['stochastic_origin_verified'])
        self.assertFalse(r._started)
        self.assertFalse(r.costs)
        self.assertEqual(r.tick,0)
        EVIDENCE['complete_source_registration']=dict(r._source_receipt, runtime_steps=0)

    def test_missing_source_and_wrong_population_fail_before_mutation(self):
        for rows in (self.complete_rows[:-1],
                     (replace(self.complete_rows[0],ue=1),*self.complete_rows[1:])):
            r=runtime(scope='complete_finite_burst',ms=1000)
            with self.assertRaises(ValueError): r.register_sources(rows)
            self.assertFalse(r._messages)
            self.assertIsNone(r._source_receipt)

    def test_zero_probability_grid_endpoints_are_not_full_benchmark_samples(self):
        for epoch in (0,999,1000):
            rows=(replace(self.complete_rows[0],generation_tick=epoch*R.MS),*self.complete_rows[1:])
            with self.assertRaisesRegex(ValueError,'positive_Beta_grid_support'):
                S.complete_source_receipt(rows,1002*R.MS)
        # Technical boundary fixtures may deliberately use g=0, but say so.
        r=runtime(); r.register_sources([source()])
        self.assertFalse(r.qualification()['complete_source_registered'])

    def test_periodic_phase_and_settlement_horizon_are_part_of_complete_contract(self):
        rows=list(self.complete_rows)
        rows[-1]=replace(rows[-1],generation_tick=1002*R.MS)
        with self.assertRaisesRegex(ValueError,'complete_periodic_schedule'):
            S.complete_source_receipt(rows,1004*R.MS)
        with self.assertRaisesRegex(ValueError,'horizon_before_original_deadline'):
            S.complete_source_receipt(self.complete_rows,999*R.MS)

    def test_complete_source_receipt_is_order_independent_and_offline(self):
        a=S.complete_source_receipt(self.complete_rows,1000*R.MS)
        b=S.complete_source_receipt(reversed(self.complete_rows),1000*R.MS)
        self.assertEqual(a,b)
        r=runtime(scope='complete_finite_burst',ms=1000)
        r.register_sources(self.complete_rows)
        view=S.ControllerPort(r).observation()
        self.assertNotIn(a['source_sha256'],repr(view))
        self.assertNotIn('source_contract',view)
        self.assertNotIn('e9999',repr(view))

    def test_unregistered_complete_source_cannot_advance_or_claim_complete(self):
        r=runtime(scope='complete_finite_burst',ms=1000)
        with self.assertRaisesRegex(ValueError,'complete_source_not_registered'): r.advance(0)
        with self.assertRaisesRegex(ValueError,'complete_source_not_registered'):
            r.terminal_summary(require_complete=True)
        self.assertFalse(r._started)

    def test_duplicate_full_batch_and_excess_PDCP_count_rejected_atomically(self):
        r=runtime(scope='complete_finite_burst',ms=1000); r.register_sources(self.complete_rows)
        with self.assertRaisesRegex(ValueError,'one_atomic_batch'): r.register_sources(self.complete_rows)
        self.assertEqual(len(r._messages),11500)
        r=runtime(ms=16)
        rows=[source('p'+str(i),0,'A0',2*i*R.MS) for i in range(2049)]
        with self.assertRaisesRegex(ValueError,'PDCP_no_wrap_source_scope'): r.register_sources(rows)
        self.assertFalse(r._messages)

    def test_calendar_does_not_count_or_queue_epoch_after_finite_horizon(self):
        r=runtime(ms=2); r.advance(2*R.MS)
        self.assertEqual(r.costs['SR_candidates_checked'],10000)
        self.assertEqual(r._calendar_until,1)
        self.assertFalse(any(kind in ('sr_tx','cg_tx') and tick>=2*R.MS
                             for tick,_,_,kind,_ in r._events))
        old=C.CausalContractRuntime(law=law(),horizon_end_tick=2*R.MS,
            gateway_policy='causal_fifo',mode='IDEAL_STRUCTURE')
        old.advance(2*R.MS)
        EVIDENCE['finite_calendar']={'old_SR_calendar_candidates':old.costs['SR_candidates_checked'],
            'new_SR_calendar_candidates':r.costs['SR_candidates_checked'],'horizon_ms':2,
            'meaning':'calendar accounting only, not actual positive SR detections'}
        self.assertEqual(old.costs['SR_candidates_checked'],15000)

    def test_ethernet_84_byte_times_have_explicit_encapsulation_basis(self):
        cost=S.ethernet_record_cost(20)
        self.assertEqual((cost['padding_bytes'],cost['frame_bytes'],cost['wire_byte_times']),(26,64,84))
        self.assertEqual(S.ethernet_record_cost(46)['wire_byte_times'],84)
        self.assertEqual(S.ethernet_record_cost(47)['wire_byte_times'],85)
        self.assertEqual(S.ethernet_record_cost(1500)['wire_byte_times'],1538)
        EVIDENCE['ethernet_framing']=cost

    def test_phase_zero_is_equivalent_to_predecessor_gateway(self):
        old,new=C.CausalFifoGateway(),S.ProfiledGateway(endpoints())
        for i in range(49):
            for gw in (old,new):
                gw.bind_decoded(str(i),(i,4,0),20)
                gw.add(SimpleNamespace(message_id=str(i)),100)
        for gw in (old,new): gw.advance_to(18*S.CYCLE)
        self.assertEqual(old.service_log,new.service_log)
        self.assertEqual(old.deliveries,new.deliveries)
        self.assertEqual(old.dropped,new.dropped)

    def test_nonzero_phase_strict_boundary_and_time_granularity(self):
        a,b=S.ProfiledGateway(endpoints(100)),S.ProfiledGateway(endpoints(100))
        for gw in (a,b):
            for token,arrival,key in [('before',99,0),('on',100,1)]:
                gw.bind_decoded(token,(key,4,0),20)
                gw.add(SimpleNamespace(message_id=token),arrival)
        a.advance_to(100+3*S.CYCLE)
        for tick in (101,100+S.CYCLE,100+2*S.CYCLE,100+3*S.CYCLE): b.advance_to(tick)
        self.assertEqual(a.service_log,b.service_log)
        self.assertEqual(a.deliveries,{'before':100+S.CYCLE,'on':100+2*S.CYCLE})

    def test_retry_deadline_depends_on_explicit_gateway_phase(self):
        evidence=[]
        for phase,expected in ((0,True),(1,False),(1544,False),(1545,True),(3839,True)):
            with self.subTest(phase=phase):
                r=runtime(phase=phase,mode='EXPLICIT_TECHNICAL',outcomes={'first':False,'retry':True})
                r.register_sources([source()]); port=S.ControllerPort(r)
                port.submit(full()); r.advance(R.MS)
                retry=full('retry',1); port.submit(retry,mode='retx',rv=2)
                prediction=port.model.birth_hypothesis(class_id='E2',generation_tick=0,grant=retry)
                r.advance(3*R.MS)
                finish=r.validation()['deliveries']['event']
                self.assertEqual(finish,phase+((55304-phase)//S.CYCLE+2)*S.CYCLE)
                self.assertEqual(finish<=2*R.MS,expected)
                self.assertEqual(prediction['earliest_empty_gateway_completion'],finish)
                self.assertEqual(r.terminal_summary(require_complete=True)['classes']['E2']['timely'],int(expected))
                evidence.append(dict(phase_ticks=phase,gateway_arrival=55304,completion=finish,
                                     original_deadline=2*R.MS,timely=expected))
        EVIDENCE['retry_phase_boundaries']=evidence

    def test_application_and_assembly_boundary_controls_retry_content(self):
        # Analytic admission condition for the first full TB: delta+lead <= 19760.
        for delay,expected in ((19660,True),(19661,False)):
            r=runtime(timing=law(delay,100)); r.register_sources([source()])
            r.issue(full()); r.advance(R.MS)
            self.assertEqual(r._assembled['first'].pdu is not None,expected)
        EVIDENCE['timing_conditions']=dict(first_full_start=19760,
            required='delta_E2 + assembly_lead <= 19760; N2 and control cutoffs separately bind',
            calibrated=False)

    def test_private_birth_noninterference_survives_new_receiver_and_phase(self):
        views,finishes,statuses=[],[],[]
        for generation in (0,R.MS):
            r=runtime(phase=100);r.register_sources([source(generation=generation)])
            r.advance(R.MS);port=S.ControllerPort(r);views.append(port.observation())
            port.submit(replace(full(epoch=1),symbol=7,rb=36));r.advance(3*R.MS)
            finishes.append(r.validation()['deliveries'])
            statuses.append(r.terminal_summary()['classes']['E2']['timely'])
        self.assertEqual(views[0],views[1]);self.assertEqual(finishes[0],finishes[1])
        self.assertEqual(statuses,[0,1])

    def test_policy_identity_feedback_and_observation_copy_are_shared(self):
        class Policy:
            model_identity=S.IDENTITY
            def decide(self,view,model):
                assert model.identity==view['identity']==self.model_identity
                assert model.endpoints.gateway_phase_ticks==view['endpoint_contract']['gateway_phase_ticks']
                return C.GrantDecision(full())
        r=runtime(phase=1);r.register_sources([source()]);port=S.ControllerPort(r)
        port.decide(Policy());ready=full().interval[1]+R.DECODE
        r.advance(ready)
        self.assertFalse(any(x.get('grant_id')=='first' for _,x in port.observation()['feedback']))
        r.advance(ready+1);view=port.observation();view['endpoint_contract']['gateway_phase_ticks']=999
        self.assertEqual(port.observation()['endpoint_contract']['gateway_phase_ticks'],1)
        class Legacy(Policy): model_identity=C.IDENTITY
        with self.assertRaisesRegex(ValueError,'legacy_or_unbound'): port.decide(Legacy())

    def test_PDCP_out_of_order_is_immediate_but_duplicate_is_not_redelivered(self):
        w=S.PdcpOutOfOrderWindow(R.MS)
        self.assertTrue(w.receive(1,10));self.assertEqual(w.rx_deliv,0)
        self.assertFalse(w.receive(1,11));self.assertTrue(w.receive(0,12))
        self.assertEqual(w.rx_deliv,2);self.assertIsNone(w.timer_deadline)
        self.assertFalse(w.receive(0,13))

    def test_PDCP_expiry_rejects_unseen_old_count_at_exact_boundary(self):
        w=S.PdcpOutOfOrderWindow(R.MS);w.receive(1,10)
        self.assertFalse(w.receive(0,10+R.MS))
        self.assertEqual((w.rx_deliv,w.rx_next),(2,2))
        self.assertIsNone(w.timer_deadline)
        before=S.PdcpOutOfOrderWindow(R.MS);before.receive(1,10)
        self.assertTrue(before.receive(0,9+R.MS))

    def test_PDCP_timer_restart_uses_expiration_time_not_poll_time(self):
        a,b=S.PdcpOutOfOrderWindow(R.MS),S.PdcpOutOfOrderWindow(R.MS)
        for w in (a,b): w.receive(1,10);w.receive(3,20)
        a.advance(10+2*R.MS)
        b.advance(10+R.MS);self.assertEqual(b.timer_deadline,10+2*R.MS)
        b.advance(10+2*R.MS)
        self.assertEqual(vars(a),vars(b));self.assertEqual(a.rx_deliv,4)

    def test_PDCP_zero_timer_and_bounded_COUNT_scope(self):
        w=S.PdcpOutOfOrderWindow(0);self.assertTrue(w.receive(1,10))
        self.assertEqual(w.rx_deliv,2);self.assertFalse(w.receive(0,10))
        with self.assertRaisesRegex(ValueError,'half_window'): w.receive(2048,11)

    def test_explicit_infinity_does_not_invent_a_finite_timeout(self):
        contract=endpoints(timer=None)
        self.assertIsNone(contract.pdcp_reordering_ms)
        w=S.PdcpOutOfOrderWindow(None)
        self.assertTrue(w.receive(1,10));self.assertTrue(w.timer_running)
        w.advance(10*R.MS)
        self.assertEqual(w.rx_deliv,0);self.assertEqual(w.rx_reord,2)
        self.assertTrue(w.receive(0,10*R.MS))
        self.assertEqual(w.rx_deliv,2);self.assertFalse(w.timer_running)
        gw=S.ProfiledGateway(contract);rx=S.ProfiledRx(5*R.MS,gw,contract)
        self.assertIsNone(rx.pdcp_duration)
        EVIDENCE['PDCP_configuration_boundary']={
            'explicit_infinity_preserves_late_unseen_count':True,
            'finite_timer_counterexample_does_not_prove_all_old_configurations_invalid':True}

    def test_receiver_does_not_forward_old_PDCP_count_after_timer(self):
        ue=B.UeBearer(0,0,skip_empty=True)
        first_id=ue.enqueue(bytes(range(20)),lcg=0,token='old',generation_tick=0,deadline_tick=R.MS)
        first=ue.build_new(0,0,32,0)
        second_id=ue.enqueue(bytes(range(20)),lcg=0,token='new',generation_tick=2*R.MS,deadline_tick=3*R.MS)
        second=ue.build_new(1,0,32,2*R.MS)
        old_gw,new_gw=C.CausalFifoGateway(),S.ProfiledGateway(endpoints(timer=1))
        old=C._GatewayRx(5*R.MS,old_gw)
        new=S.ProfiledRx(5*R.MS,new_gw,endpoints(timer=1))
        counts=[]
        for rx in (old,new):
            rx.register(0,*first_id,'old',0,R.MS);rx.register(0,*second_id,'new',2*R.MS,3*R.MS)
            self.assertEqual(len(rx.receive(0,1,0,second,True,2*R.MS+100).private_completed),1)
            late=rx.receive(0,0,0,first,True,3*R.MS+100)
            counts.append(len(late.private_completed))
        self.assertEqual(counts,[1,0])
        EVIDENCE['PDCP_old_count_counterexample']=dict(old_forwarded=counts[0],new_forwarded=counts[1],
            timer_ms=1,first_received_count=1,delayed_count=0,scope='receiver component, not business frequency')

    def test_new_qualification_keeps_empirical_and_algorithmic_limits(self):
        r=runtime();q=r.qualification()
        self.assertTrue(q['gateway_phase_explicit']);self.assertTrue(q['receiver_PDCP_window_and_timer'])
        self.assertFalse(q['physical_last_bit_time_modelled'])
        self.assertEqual(q['completion_semantics'],'cycle_end_accounting')
        self.assertFalse(q['empirical_scenario_validated']);self.assertFalse(q['full_business_comparison_ready'])
        self.assertNotIn('two 7124',r.profile['research_ue_capability_profile']['processing_timing_identity'])
        self.assertNotIn('original overflow',r.profile['unchanged_parent_scope']['CQF'])

    def test_five_classes_and_same_UE_two_LCGs_cross_new_receiver(self):
        r=runtime(phase=100,ms=4)
        r.register_sources([source('A0',0,'A0'),source('B0',2,'B0'),
            source('A1',1,'A1',R.MS),source('B1',3,'B1',2*R.MS),source('E2',0)])
        S.ControllerPort(r).submit(full('mixed',ue=0))
        r.advance(4*R.MS)
        rows=r.terminal_summary(require_complete=True)['classes']
        self.assertEqual(set(rows),set(C.CLASSES))
        self.assertTrue(all(x['generated']==x['timely']==1 for x in rows.values()))
        self.assertEqual(len(r._cqf.service_log),5)
        self.assertIn((0,3),r._rx.pdcp_windows)
        self.assertIn((0,4),r._rx.pdcp_windows)


if __name__=='__main__': unittest.main()
