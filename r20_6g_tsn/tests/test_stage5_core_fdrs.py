"""Core policy tests: control scope, information, neural update and evidence.

Model-specific tests deliberately import the optional external training runtime;
the protected G4 stdlib kernel never imports torch or a legacy simulator.
"""
from copy import deepcopy
from dataclasses import fields, replace
import json
from pathlib import Path
import unittest
from baseline_training.fdrs_runtime import InjectorPolicy, MonotonicMixer
from baseline_training.train_fdrs import Learner, bellman_targets, make_dataset, training_records
from r20_6g_tsn.baselines.fdrs_contract import GatewayContext, GatewayDecision, LocalAllocatedWindow, load_contract
from r20_6g_tsn.baselines.fdrs_policy import PaperFDRS
from r20_6g_tsn.baselines.fifo import FIFO
from r20_6g_tsn.baselines.edf import EDF
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.adapters.gateway_offset_adapter import GatewayScheduledSimulator
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import load_scenarios


class OffsetFixture(FIFO):
    """Test fixture, not another literature baseline."""
    gateway_horizon=8
    def __init__(self, offset, identity=None):
        self.offset=offset;self.identity=identity;self.seen=[]
    def select_gateway(self,context):
        self.seen.append(context)
        return GatewayDecision(self.identity or context.packet_id,self.offset)


def context(tick=12512,attempt=1):
    return GatewayContext(tick,'a',0,30720,20,attempt,3840,3,'radio_then_gateway')


def radio(policy,outcomes=(True,True)):
    sim=GatewayScheduledSimulator(load_model_config(),policy,{'a':outcomes})
    sim.add_trace((PacketSpec('a',0,30720),));sim.run()
    return sim


class GatewayTests(unittest.TestCase):
    def test_zero_offset_matches_core(self):
        a=radio(OffsetFixture(0));b=ScheduledSimulator(load_model_config(),FIFO(),{'a':(True,True)})
        b.add_trace((PacketSpec('a',0,30720),));b.run()
        self.assertEqual(a.export()['packets'],b.export()['packets']);self.assertEqual(a.log,b.log)
    def test_offset_is_hold_not_priority(self):
        sim=radio(OffsetFixture(1));p=sim.packets['a']
        self.assertEqual(p.first_tx_tick,7688);self.assertEqual(p.cqf_enqueue_tick,16352)
        self.assertEqual(p.delivery_tick,23040)
    def test_no_injection_denominator(self):
        sim=radio(OffsetFixture(-1));self.assertEqual(sim.metrics()['on_time_fraction'],[0,1])
        self.assertEqual(sim.packets['a'].failure_reason,'literature_policy_no_injection')
    def test_late_action_not_repaired(self):
        sim=radio(OffsetFixture(4));self.assertEqual(sim.packets['a'].delivery_tick,34560)
        self.assertFalse(sim.packets['a'].on_time);self.assertEqual(sim.report()['metrics']['offset_deadline_risks'],1)
    def test_retry_offset_zero_keeps_tick_chain(self):
        p=radio(OffsetFixture(0),(False,True)).packets['a']
        self.assertEqual((p.retransmission_tick,p.cqf_enqueue_tick,p.delivery_tick),(20856,25680,30720))
    def test_retry_hold_misses_without_hiding_packet(self):
        sim=radio(OffsetFixture(1),(False,True));p=sim.packets['a']
        self.assertEqual(p.delivery_tick,34560);self.assertEqual(sim.metrics()['on_time_fraction'],[0,1])
    def test_double_failure_has_no_gateway_decision(self):
        sim=radio(OffsetFixture(0),(False,False));self.assertEqual(sim.gateway_decisions,[])
        self.assertEqual(sim.metrics()['generated'],1)
    def test_out_of_domain(self):
        sim=radio(OffsetFixture(7));self.assertEqual(sim.report()['metrics']['invalid_gateway_actions'],1)
        self.assertEqual(sim.packets['a'].failure_reason,'invalid_offset_domain')
    def test_noninteger_offset(self):
        self.assertEqual(radio(OffsetFixture(1.0)).packets['a'].failure_reason,'invalid_offset_type')
    def test_bool_is_not_integer_action(self):
        self.assertEqual(radio(OffsetFixture(True)).packets['a'].failure_reason,'invalid_offset_type')
    def test_wrong_packet_identity(self):
        self.assertEqual(radio(OffsetFixture(0,'other')).packets['a'].failure_reason,'invalid_gateway_identity')
    def test_no_future_fields(self):
        names={f.name for f in fields(GatewayContext)}
        self.assertTrue(names.isdisjoint({'outcomes','future_arrivals','cqf_queue','next_failure','delivered'}))
    def test_boundary_not_rounded_by_adapter(self):
        sim=GatewayScheduledSimulator(load_model_config(),OffsetFixture(0));sim.add_gateway_trace((PacketSpec('a',0,30720),),{'a':26880});sim.run()
        self.assertEqual(sim.packets['a'].delivery_tick,34560)
    def test_before_boundary(self):
        sim=GatewayScheduledSimulator(load_model_config(),OffsetFixture(0));sim.add_gateway_trace((PacketSpec('a',0,30720),),{'a':26879});sim.run()
        self.assertEqual(sim.packets['a'].delivery_tick,30720)
    def test_same_offset_conflict_is_real_buffer_overflow(self):
        sim=GatewayScheduledSimulator(load_model_config(),OffsetFixture(0));specs=(PacketSpec('a',0,30720),PacketSpec('b',0,30720))
        sim.add_gateway_trace(specs,{'a':26879,'b':26879});sim.run()
        self.assertEqual(sim.report()['metrics']['cqf_overflow'],1);self.assertEqual(sim.metrics()['generated'],2)
    def test_all_existing_cases_fifo_edf_match(self):
        c=load_model_config();cases,_=load_scenarios(c)
        for case in cases:
            for factory in (FIFO,EDF):
                with self.subTest(case=case.name,policy=factory.__name__):
                    old=ScheduledSimulator(c,factory(),case.outcome_mapping());new=GatewayScheduledSimulator(c,factory(),case.outcome_mapping())
                    for sim in (old,new):
                        if case.gateway_entries:sim.add_gateway_trace(case.packets,dict(case.gateway_entries))
                        else:sim.add_trace(case.packets)
                        sim.run()
                    self.assertEqual(old.export()['packets'],new.export()['packets']);self.assertEqual(old.log,new.log)


class WindowTests(unittest.TestCase):
    def make(self,branch='interpretation_B'):
        return LocalAllocatedWindow(horizon=8,interpretation=branch)
    def test_empty(self):self.assertEqual(self.make().matrix.rows,((0,)*8,))
    def test_first_service_not_release_column(self):
        w=self.make();w.observation(context());w.reserve(0)
        self.assertEqual(w.matrix.rows[0],(0,1,0,0,0,0,0,0))
    def test_conflict(self):
        w=self.make();self.assertFalse(w.reserve(0));self.assertTrue(w.reserve(0))
    def test_two_distinct_offsets(self):
        w=self.make();self.assertFalse(w.reserve(0));self.assertFalse(w.reserve(1))
    def test_window_AB_difference(self):
        a=self.make('interpretation_A');b=self.make()
        for w in (a,b):w.reserve(1);w.move_to(1)
        self.assertEqual(a.matrix.rows[0],(0,0,0,1,0,0,0,0))
        self.assertEqual(b.matrix.rows[0],(0,1,0,0,0,0,0,0))
    def test_semantic_expired(self):
        w=self.make();w.reserve(0);w.move_to(2);self.assertEqual(w.matrix.rows,((0,)*8,))
    def test_window_no_backward(self):
        w=self.make();w.move_to(2)
        with self.assertRaises(ValueError):w.move_to(1)
    def test_size_mapping_explicit(self):
        with self.assertRaises(ValueError):self.make().observation(replace(context(),payload_bytes=21))
    def test_k_zero_based(self):
        self.assertEqual(self.make().observation(context())[3],0)
        self.assertEqual(self.make().observation(context(attempt=2))[3],1)
    def test_no_age_or_legal_offset_added_to_network(self):
        a=self.make().observation(context());b=self.make().observation(replace(context(),legal_latest_offset=-1))
        self.assertEqual(a,b);self.assertEqual(len(a),12)
    def test_action_upper_service_column(self):
        w=self.make();w.reserve(6);self.assertEqual(w.matrix.rows[0][7],1)
        with self.assertRaises(ValueError):w.reserve(7)


class NeuralTests(unittest.TestCase):
    def test_seed_reset(self):
        s=load_contract();a=InjectorPolicy(s,seed=42);b=InjectorPolicy(s,seed=42)
        self.assertEqual(a.choose((0,)*12),b.choose((0,)*12));self.assertEqual(a.last_sample,b.last_sample)
    def test_recurrent_history_and_previous_action(self):
        p=InjectorPolicy(load_contract(),seed=42);p.choose((0,)*12);p.choose((0,)*12)
        self.assertTrue(any(p.last_sample['hidden_before']));self.assertEqual(sum(p.last_sample['input'][12:20]),1)
    def test_paper_network_shape(self):
        p=InjectorPolicy(load_contract(),seed=42)
        self.assertEqual((p.network.encoder.in_features,p.network.hidden_dim,p.network.head.out_features),(21,128,8))
    def test_monotonic_two_agent_mixer(self):
        import baseline_training.fdrs_runtime as runtime
        t=runtime.torch;m=MonotonicMixer(13,agents=2);q=t.tensor([[1.,2.]],requires_grad=True)
        m(q,t.zeros(1,13)).sum().backward();self.assertTrue(bool((q.grad>=0).all()))
    def test_terminal_does_not_bootstrap(self):
        import baseline_training.fdrs_runtime as runtime
        t=runtime.torch;self.assertEqual(bellman_targets(t.tensor([10.]),t.tensor([1.]),t.tensor([100.]),.99).item(),10)
    def test_nonterminal_discount(self):
        import baseline_training.fdrs_runtime as runtime
        t=runtime.torch;self.assertAlmostEqual(bellman_targets(t.tensor([1.]),t.tensor([0.]),t.tensor([2.]),.99).item(),2.98,places=5)
    def test_reward_is_not_silently_redesigned(self):
        s=load_contract();p=PaperFDRS('interpretation_B');sim=radio(p)
        r=training_records(p,sim,s);self.assertEqual(r[-1]['reward'],int(sim.packets['a'].on_time)+10)
        self.assertTrue(r[-1]['terminal'])
    def test_gradient_update_and_target_sync(self):
        s=deepcopy(load_contract());s['batch_size']['value']=1;s['target_period']['value']=1
        p=PaperFDRS('interpretation_B');sim=radio(p);learner=Learner(p,s)
        import random
        result=learner.update([training_records(p,sim,s)],random.Random(0))
        self.assertIsNotNone(result);self.assertEqual(learner.syncs,1);self.assertEqual(learner.updates,1)
    def test_training_dataset_identical_for_branches(self):
        s=load_contract();c=load_model_config();a=make_dataset(c,s);b=make_dataset(c,s)
        self.assertEqual(a,b);self.assertEqual(len(a['episodes']),516)
        self.assertEqual(len(a['episodes'][0]['packets']),32)
    def test_contract_retains_uncertainty(self):
        s=load_contract();self.assertFalse(s['author_model']);self.assertEqual(len(s['matrix_interpretations']),2)
        self.assertTrue(s['unknowns']);self.assertFalse(s['own_virtual_queue'])


if __name__=='__main__':unittest.main()
