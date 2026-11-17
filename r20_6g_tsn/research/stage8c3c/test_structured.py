"""No-training tests: causal observer, receiver integral, joint O and real actor."""
from dataclasses import replace
from fractions import Fraction as F
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from rl_training.stage8c3c_actor import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT.parent))
from r20_6g_tsn.structured_rl.contracts import make_contract,load_settings
from r20_6g_tsn.structured_rl.observer import PublicPacket,Outcome,ReleasedReport,FlowView,Observation,CausalObserver
from r20_6g_tsn.structured_rl.receiver import ReceiverMonitor
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity,OpportunityBudgetError
from r20_6g_tsn.structured_rl.actor import StructuredActor,parameter_hash
from r20_6g_tsn.structured_rl.adapter import ReportedSimulator,MonitorEvent
from r20_6g_tsn.structured_rl.comparators import replace_average_signal,GuidanceRule,SharedDecisionView
from r20_6g_tsn.structured_rl.transitions import TransitionRecorder
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.event_engine import PRIORITY,EventType
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.baselines.base_scheduler import Candidate,Context,FeedbackObservation

MODEL = load_model_config(require_verified_gates=False)

def fixture(deadlines=(30720,30720), z=(F(2),F(1)), y=None, classes=None,
            generations=None, first=None, origin=0, attempts=None, L=None):
    classes = classes or ('B',)*len(deadlines); first = first or (None,)*len(deadlines)
    generations = generations or (origin,)*len(deadlines); attempts = attempts or (0,)*len(deadlines)
    contracts = [make_contract(chr(65+j),classes[j]) for j in range(len(deadlines))]
    pp = tuple(PublicPacket(chr(65+j),chr(65+j),generations[j],deadlines[j],
                           generations[j]+MODEL.preparation_ticks,20,attempts[j]) for j in range(len(deadlines)))
    op = next(q for q in MODEL.opportunities(origin+7688) if q.start_tick==origin+7688)
    cc = tuple(Candidate(p.packet_id,p.flow_id,p.flow_id,p.generation,p.deadline,p.ready,p.attempts,256)
               for p in pp if p.ready<=op.start_tick and MODEL.optimistic_delivery(op.end_tick)<=p.deadline)
    context = Context(op.start_tick,op.opportunity_id,op.end_tick,op.rb_indices,op.budget_bits,cc,(),len(pp),())
    views = tuple(FlowView(c,F(z[j]),F(y[j]) if c.has_time and y is not None else (F(0) if c.has_time else None),
                          origin,first[j],None,1,True,0,0,0,F(0)) for j,c in enumerate(contracts))
    obs = Observation(context.tick,views,pp,tuple(p.packet_id for p in cc),MODEL.cqf_phase_ticks,len(pp))
    ops = tuple(q for q in MODEL.opportunities(max(deadlines)) if q.start_tick>=context.tick)
    O = JointOpportunity(MODEL).calculate(obs,context,window_override=ops[:L] if L else None)
    return obs,context,O

class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.c = make_contract('A','A'); self.o=CausalObserver([self.c],MODEL)
        self.p=PublicPacket('a','A',0,30720,7124);self.o.register_generated(self.p,0)
    def report(self, left=0, U=0, outcomes=(),first=None):
        return ReleasedReport('A',left,left+3840,left+7680,U,outcomes,first,None)
    def test_future_report_rejected(self):
        with self.assertRaises(ValueError):self.o.accept_released(self.report(),7679)
    def test_equal_release_accepted(self):
        self.o.accept_released(self.report(),7680);self.assertEqual(self.o._flows['A']['watermark'],3840)
    def test_duplicate_report_rejected(self):
        self.o.accept_released(self.report(),7680)
        with self.assertRaises(ValueError):self.o.accept_released(self.report(),7680)
    def test_bad_time_integral_rejected(self):
        with self.assertRaises(ValueError):self.o.accept_released(self.report(U=3841),7680)
    def test_class_B_mask_none(self):
        o=CausalObserver([make_contract('B')],MODEL);self.assertIsNone(o._flows['B']['Y'])
    def test_business_B_new_and_legacy_separate(self):
        self.assertEqual(make_contract('b').epsilon,F(1,5));self.assertEqual(make_contract('b','B_legacy').epsilon,F(1,10))
    def test_no_receiver_capability(self):
        self.assertFalse(any(k in self.o.__dict__ for k in ('receiver','simulator','outcomes','future_trace')))
    def test_future_packet_rejected(self):
        with self.assertRaises(ValueError):self.o.register_generated(replace(self.p,packet_id='b',generation=1),0)
    def test_feedback_future_rejected(self):
        ctx=fixture()[1];ctx=replace(ctx,candidates=(),feedback_history=(FeedbackObservation('a',ctx.tick+1,1,True),))
        with self.assertRaises(ValueError):self.o.refresh(ctx)
    def test_pending_no_true_state_fill(self):
        ctx=fixture()[1];ctx=replace(ctx,candidates=(),service_history=(('a',7688,'0:0'),))
        v=self.o.refresh(ctx);self.assertTrue(v.packets[0].feedback_pending);self.assertEqual(v.flows[0].Z,0)
    def test_status_timestamp_guard(self):
        with self.assertRaises(ValueError):self.o.accept_released(self.report(first=3841),7680)
    def test_empty_vector_cost_once(self):
        self.o.accept_released(self.report(),7680);rows,c=self.o.take_costs(0)
        self.assertEqual(len(rows),1);self.assertEqual(self.o.take_costs(c)[0],())
    def test_packet_settlement_at_deadline_batch(self):
        for right in range(3840,30721,3840):
            x=(Outcome('a',30720,1),) if right==30720 else ()
            self.o.accept_released(self.report(right-3840,outcomes=x,first=30720 if x else None),right+3840)
        self.assertEqual(self.o._flows['A']['Z'],F(9,10));self.assertEqual(self.o._flows['A']['N'],1)
    def test_atomic_invalid_payload(self):
        bad=self.report(outcomes=(Outcome('unknown',1,1),))
        with self.assertRaises(ValueError):self.o.accept_released(bad,7680)
        self.assertEqual(self.o._flows['A']['watermark'],0)

class ReceiverTests(unittest.TestCase):
    def receiver(self): return ReceiverMonitor([make_contract('A','A')])
    def test_equal_deadline_timely(self):
        r=self.receiver();r.register(PublicPacket('a','A',0,30720,7124));r.delivered('a',30720);r.deadline('a',30720)
        self.assertEqual(r.state['A']['outcomes'][0].miss,0)
    def test_late_not_drop_or_restore(self):
        r=self.receiver();r.register(PublicPacket('a','A',0,30720,7124));r.deadline('a',30720);r.delivered('a',30721)
        self.assertEqual(r.deliveries['a'],30721);self.assertEqual(r.state['A']['first'],30720)
    def test_strict_survival_plus_one_tick(self):
        r=self.receiver();r.register(PublicPacket('a','A',0,30720,7124));r.deadline('a',30720)
        r.advance('A',92161);self.assertEqual(r.state['A']['total_U'],0)
        r.advance('A',92162);self.assertEqual(r.state['A']['total_U'],1)
    def test_fresh_restores(self):
        r=self.receiver();r.register(PublicPacket('a','A',0,30720,7124));r.deadline('a',30720)
        r.register(PublicPacket('b','A',122880,153600,130004));r.delivered('b',142080)
        self.assertEqual(r.state['A']['total_U'],49919);self.assertIsNone(r.state['A']['first'])
    def test_retry_delays_recovery(self):
        r=self.receiver();r.register(PublicPacket('a','A',0,30720,7124));r.deadline('a',30720)
        r.register(PublicPacket('b','A',122880,153600,130004));r.delivered('b',153600)
        self.assertEqual(r.state['A']['total_U'],61439)
    def test_integral_partition_invariant(self):
        a,b=self.receiver(),self.receiver()
        for r in (a,b):r.register(PublicPacket('p','A',0,30720,7124));r.deadline('p',30720)
        for t in range(96000,153601,3840):a.advance('A',t)
        b.advance('A',153600);self.assertEqual(a.state['A']['total_U'],b.state['A']['total_U'])
    def test_class_B_has_no_unavailability(self):
        r=ReceiverMonitor([make_contract('B')]);r.register(PublicPacket('a','B',0,30720,7124));r.deadline('a',30720);r.advance('B',200000)
        self.assertEqual(r.state['B']['total_U'],0)

class OpportunityActorTests(unittest.TestCase):
    def setUp(self):self.actor=StructuredActor()
    def runf(self,**kwargs):
        obs,ctx,O=fixture(**kwargs);return obs,ctx,O,self.actor(obs,O,ctx)
    def test_Z_flip_real_actor(self):
        a=self.runf(deadlines=(19200,19200),z=(2,1));b=self.runf(deadlines=(19200,19200),z=(1,2))
        self.assertEqual(self.actor.action(a[3],a[2],greedy=True),'A');self.assertEqual(self.actor.action(b[3],b[2],greedy=True),'B')
    def test_time_debt_can_override_average_debt(self):
        _,_,O,out=self.runf(deadlines=(92160,80640),classes=('B','A'),z=(2,1),y=(0,491520),
                          generations=(61440,49920),first=(None,19200),origin=61440,L=1)
        self.assertEqual(self.actor.action(out,O,greedy=True),'B')
    def test_zero_Y_preserves_counter_boundary(self):
        _,_,O,out=self.runf(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(0,0),
                          generations=(49920,61440),first=(19200,None),origin=61440,L=1)
        self.assertEqual(self.actor.action(out,O,greedy=True),'B')
    def test_positive_Y_restoration_pressure(self):
        _,_,O,out=self.runf(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(61440,0),
                          generations=(49920,61440),first=(19200,None),origin=61440,L=1)
        self.assertEqual(self.actor.action(out,O,greedy=True),'A')
    def test_H_identical_but_O_changes_ranking(self):
        a=self.runf(deadlines=(61440,)*3,z=(F(11,10),1,1));b=self.runf(deadlines=(61440,56400,56400),z=(F(11,10),1,1))
        self.assertEqual(a[2].H,b[2].H)
        self.assertEqual(self.actor.action(a[3],a[2],greedy=True),'A');self.assertIn(self.actor.action(b[3],b[2],greedy=True),('B','C'))
    def test_unreachable_high_Z_excluded(self):
        _,_,O,out=self.runf(deadlines=(7687,19200),z=(99999,1),L=1)
        self.assertNotIn('A',O.action_ids);self.assertEqual(self.actor.action(out,O,greedy=True),'B')
    def test_last_retry_H_priority(self):
        _,_,O,out=self.runf(deadlines=(30720,61440),attempts=(1,0),z=(1,10**9))
        # A has a next success opportunity too, so use last nominal deadline.
        obs,ctx,O=fixture(deadlines=(19200,61440),attempts=(1,0),z=(1,10**9))
        out=self.actor(obs,O,ctx);self.assertEqual(self.actor.action(out,O,greedy=True),'A')
    def test_empty_candidates_idle(self):
        _,_,O,out=self.runf(deadlines=(7687,),z=(1,))
        self.assertEqual(O.action_ids,('idle',));self.assertEqual(out['probabilities'].tolist(),[1.0])
    def test_legal_probability_only(self):
        _,_,O,out=self.runf(deadlines=(19200,61440),z=(1,100))
        self.assertTrue(all(float(p.detach())==0 for p,ok in zip(out['probabilities'],O.legal_mask) if not ok))
    def test_large_debt_finite(self):
        _,_,O,out=self.runf(classes=('A','B'),z=(10**100,0),y=(10**100,0))
        self.assertTrue(torch.isfinite(out['probabilities']).all());self.assertTrue(torch.isfinite(out['scores']).all())
    def test_Z_guidance_monotone(self):
        a=self.runf(deadlines=(19200,19200),z=(1,1));b=self.runf(deadlines=(19200,19200),z=(3,1))
        self.assertGreater(float(b[3]['guidance'][0]),float(a[3]['guidance'][0]))
    def test_Y_guidance_monotone(self):
        a=self.runf(deadlines=(80640,92160),classes=('A','B'),z=(1,1),y=(0,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1)
        b=self.runf(deadlines=(80640,92160),classes=('A','B'),z=(1,1),y=(61440,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1)
        self.assertGreater(float(b[3]['guidance'][0]),float(a[3]['guidance'][0]))
    def test_unsafe_time_channel_suppressed(self):
        obs,ctx,O=fixture(classes=('A','B'),y=(61440,0))
        obs=replace(obs,flows=(replace(obs.flows[0],time_opportunity_safe=False),obs.flows[1]))
        O=JointOpportunity(MODEL).calculate(obs,ctx);self.assertFalse(O.time_masks[0]);self.assertEqual(O.delta_U[0][0],0)
    def test_high_Z_no_marginal_repayment_has_zero_guidance(self):
        obs,ctx,_=fixture(deadlines=(61440,61440),z=(10000,1))
        model=replace(MODEL,tb_failure_probability=F(0))
        O=JointOpportunity(model).calculate(obs,ctx);out=self.actor(obs,O,ctx)
        self.assertTrue(out['guidance'].eq(0).all())
    def test_physical_encoder_deadline_dependency(self):
        a=self.runf();b=self.runf(deadlines=(61440,30720))
        self.assertFalse(torch.equal(a[3]['embedding'],b[3]['embedding']))
    def test_constraint_encoder_isolated(self):
        a=self.runf(z=(1,1));b=self.runf(z=(3,1))
        self.assertTrue(torch.equal(a[3]['embedding'],b[3]['embedding']));self.assertFalse(torch.equal(a[3]['guidance'],b[3]['guidance']))
    def test_O_encoder_isolated(self):
        obs,ctx,O=fixture();out=self.actor(obs,O,ctx)
        alt=replace(O,delta_X=tuple(tuple(F(0) for _ in row) for row in O.delta_X))
        b=self.actor(obs,alt,ctx);self.assertTrue(torch.equal(out['embedding'],b['embedding']));self.assertFalse(torch.equal(out['guidance'],b['guidance']))
    def test_parameters_unchanged_by_forward_and_gradient(self):
        obs,ctx,O=fixture();before=parameter_hash(self.actor);out=self.actor(obs,O,ctx)
        g=torch.autograd.grad(out['utility'].sum(),self.actor.utility_head.weight)[0]
        self.assertGreater(float(g.abs().sum()),0);self.assertEqual(before,parameter_hash(self.actor))
    def test_seed_initialization_repeatable(self):self.assertEqual(parameter_hash(self.actor),parameter_hash(StructuredActor()))
    def test_save_load_and_sampler_repeatable(self):
        obs,ctx,O=fixture()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'initial.pt';self.actor.save_initial(path);other=StructuredActor.load_initial(path)
            self.assertEqual(parameter_hash(self.actor),parameter_hash(other))
            self.assertEqual([self.actor.action(self.actor(obs,O,ctx),O) for _ in range(12)],
                             [other.action(other(obs,O,ctx),O) for _ in range(12)])
    def test_node_budget_explicit(self):
        obs,ctx,O=fixture();s=load_settings();s['opportunity']['max_nodes']=1
        with self.assertRaises(OpportunityBudgetError):JointOpportunity(MODEL,s).calculate(obs,ctx)
    def test_candidate_budget_explicit(self):
        obs,ctx,O=fixture();s=load_settings();s['opportunity']['max_candidates']=1
        with self.assertRaises(OpportunityBudgetError):JointOpportunity(MODEL,s).calculate(obs,ctx)
    def test_opportunity_no_teacher_import(self):
        source=inspect.getsource(sys.modules[JointOpportunity.__module__])
        self.assertNotIn('import exact_control',source);self.assertNotIn('import opportunity_review',source)
    def test_packet_and_flow_permutation_equivariant(self):
        obs,ctx,O=fixture(classes=('A','B'),z=(2,1),y=(61440,0));out=self.actor(obs,O,ctx)
        alt_obs=replace(obs,flows=tuple(reversed(obs.flows)),packets=tuple(reversed(obs.packets)))
        rows=tuple(reversed(range(len(O.action_ids))))
        def permute(matrix):return tuple(tuple(reversed(matrix[j])) for j in rows)
        alt_O=replace(O,flow_ids=tuple(reversed(O.flow_ids)),action_ids=tuple(O.action_ids[j] for j in rows),
            legal_mask=tuple(O.legal_mask[j] for j in rows),H=tuple(O.H[j] for j in rows),
            X=permute(O.X),U=permute(O.U),delta_X=permute(O.delta_X),delta_U=permute(O.delta_U),
            time_masks=tuple(reversed(O.time_masks)))
        other=self.actor(alt_obs,alt_O,ctx)
        self.assertTrue(torch.allclose(other['scores'],out['scores'][list(rows)]))
        self.assertTrue(torch.allclose(other['embedding'],out['embedding'][list(rows)]))
    def test_forged_unready_candidate_rejected(self):
        obs,ctx,O=fixture();obs=replace(obs,packets=(replace(obs.packets[0],ready=ctx.tick+1),obs.packets[1]))
        with self.assertRaises(ValueError):JointOpportunity(MODEL).calculate(obs,ctx)
    def test_stat_comparators_same_information(self):
        obs,ctx,O=fixture(classes=('A','B'),y=(61440,0));obs=replace(obs,flows=tuple(replace(v,N=10,M=3,ewma=F(1,2)) for v in obs.flows))
        alt=replace_average_signal(obs,'EWMA');self.assertEqual(alt.packets,obs.packets);self.assertEqual(alt.flows[0].Y,obs.flows[0].Y)
        self.assertEqual(alt.flows[0].Z,F(2,5));self.assertEqual(replace_average_signal(obs,'cumulative').flows[1].Z,F(1,10))

class IntegrationTests(unittest.TestCase):
    def sim(self,outcomes,gen=0,D=30720,cls='A'):
        sim=ReportedSimulator(MODEL,[make_contract('f',cls)],StructuredActor(),{'p':outcomes},greedy=True)
        sim.add_trace((PacketSpec('p',gen,D,20,'f','ue0'),));sim.run();return sim
    def test_first_success_exact(self):self.assertEqual(self.sim([True]).packets['p'].delivery_tick,19200)
    def test_retry_exact_deadline(self):
        s=self.sim([False,True]);self.assertEqual(s.packets['p'].delivery_tick,30720);self.assertTrue(s.packets['p'].on_time)
        self.assertEqual(s.observer._flows['f']['M'],0)
    def test_double_failure_retained(self):
        s=self.sim([False,False]);self.assertEqual(s.observer._flows['f']['N'],1);self.assertEqual(s.observer._flows['f']['M'],1)
        self.assertFalse(s.packets['p'].delivered)
    def test_future_outcome_prefix_nonleakage(self):
        a=self.sim([True]);b=self.sim([False,True]);aa=a.scheduler.audit[0];bb=b.scheduler.audit[0]
        self.assertEqual(aa['observation'],bb['observation']);self.assertEqual(aa['actor']['probabilities'],bb['actor']['probabilities'])
    def test_future_arrival_prefix_nonleakage(self):
        a=self.sim([True]);b=ReportedSimulator(MODEL,[make_contract('f','A')],StructuredActor(),{'p':[True],'future':[False,False]},greedy=True)
        b.add_trace((PacketSpec('p',0,30720,20,'f','ue0'),PacketSpec('future',100000,30720,20,'f','ue0')));b.run()
        self.assertEqual(a.scheduler.audit[0]['observation'],b.scheduler.audit[0]['observation'])
    def test_delay_tail_release_complete(self):
        s=self.sim([False,False]);self.assertEqual(s.observer._flows['f']['watermark'],s.tail_accounting_tick)
        self.assertFalse(s.queue._heap);self.assertEqual(s.receiver.watermark,s.tail_accounting_tick)
        for r in s.observer.report_log:self.assertEqual(r.release-r.end,3840)
    def test_global_G4_priorities_unchanged(self):
        before=dict(PRIORITY);self.sim([True]);self.assertEqual(PRIORITY,before);self.assertNotIn(MonitorEvent.MEASUREMENT,PRIORITY)
    def test_partial_episode_rejected(self):
        s=ReportedSimulator(MODEL,[make_contract('f','A')],StructuredActor(),{'p':[True]})
        with self.assertRaises(ValueError):s.run(30000)
    def test_tail_cost_total_matches_metrics(self):
        s=self.sim([False,False]);costs,_=s.observer.take_costs(0)
        self.assertEqual(sum(r['average_channel'] for r in costs),F(9,10))
    def test_report_order_same_tick_not_current_measurement_leak(self):
        s=ReportedSimulator(MODEL,[make_contract('f','A')],StructuredActor(),{})
        # Measurement3840 -> release7680; a new measurement7680 is later priority.
        s._schedule_monitor(7680,MonitorEvent.MEASUREMENT,70)
        event=s.queue.pop();s._handle(event)
        event=s.queue.pop();self.assertEqual(event.kind,MonitorEvent.REPORT_RELEASE);s._handle(event)
        self.assertEqual(s.observer._flows['f']['watermark'],3840)
        event=s.queue.pop();self.assertEqual(event.kind,MonitorEvent.MEASUREMENT);s._handle(event)
        self.assertEqual(s.observer._flows['f']['watermark'],3840)
    def test_empty_episode_flushes_zero_denominator(self):
        s=ReportedSimulator(MODEL,[make_contract('f','A')],StructuredActor(),{});s.run()
        self.assertEqual(s.observer._flows['f']['N'],0);self.assertFalse(s.queue._heap)
    def test_extreme_CQF_phase_forward_stable(self):
        m=replace(MODEL,cqf_phase_ticks=3839)
        s=ReportedSimulator(m,[make_contract('f','A')],StructuredActor(),{'p':[True]},greedy=True)
        s.add_trace((PacketSpec('p',0,30720,20,'f','ue0'),));s.run()
        self.assertTrue(all(all(torch.isfinite(torch.tensor(d['actor']['probabilities']))) for d in s.scheduler.audit))
    def test_terminal_reward_exact_once(self):
        s=self.sim([False,True]);self.assertEqual(sum(r['on_time_reward'] for r in s.transitions.transitions),1)
        self.assertTrue(s.transitions.transitions[-1]['terminal'])
    def test_tail_vector_cost_not_discarded(self):
        s=self.sim([False,False]);labels=s.transitions.prelude+[c for r in s.transitions.transitions for c in r['vector_costs']]
        self.assertEqual(len(labels),len(s.observer.cost_ledger));self.assertEqual(sum(c['average_channel'] for c in labels),F(9,10))
    def test_late_delivery_reward_zero(self):
        r=TransitionRecorder([make_contract('f','A')]);r.action(7688,'p');r.delivery('p',30721,30720)
        self.assertEqual(r.transitions[0]['on_time_reward'],0)
    def test_duplicate_delivery_credit_rejected(self):
        r=TransitionRecorder([make_contract('f','A')]);r.action(7688,'p');r.delivery('p',19200,30720)
        with self.assertRaises(ValueError):r.delivery('p',19200,30720)
    def test_CQF_only_late_packet_never_becomes_drop(self):
        s=ReportedSimulator(MODEL,[make_contract('f','A')],StructuredActor(),{})
        s.add_gateway_trace((PacketSpec('p',0,30720,20,'f','ue0'),),{'p':30720});s.run()
        self.assertTrue(s.packets['p'].delivered);self.assertFalse(s.packets['p'].on_time)
        self.assertEqual(s.observer._flows['f']['N'],1);self.assertEqual(s.observer._flows['f']['M'],1)
        self.assertEqual(len(s.transitions.exogenous_deliveries),1);self.assertFalse(s.transitions.exogenous_deliveries[0]['on_time'])

if __name__=='__main__':unittest.main()
