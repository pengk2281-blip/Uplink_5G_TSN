import copy
from dataclasses import replace
from fractions import Fraction
import tempfile
from pathlib import Path
import unittest

from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.mechanisms.constraint_state import ConstraintEnvironment, VARIANTS
from r20_6g_tsn.experiments.stage8_protocol import settings
from r20_6g_tsn.experiments.stage8_constraint_final import history_examples, specs_for, flow_metrics, paired
from rl_training.constraint_final_runtime import ConstraintPPO
from rl_training.ppo_runtime import PPO


class FinalConstraintTests(unittest.TestCase):
    def setUp(self):
        self.c=load_model_config()

    def scenario(self, two=False, outcomes=(True,True), deadline=1, future=False):
        packets=[PacketSpec('a',0,deadline*self.c.ticks_per_ms,20,'f0','u0')]
        if two:
            packets.append(PacketSpec('b',0,2*self.c.ticks_per_ms,20,'f1','u1'))
        if future:
            packets.append(PacketSpec('future',4*self.c.ticks_per_ms,self.c.deadline_ticks,20,'f2','u2'))
        return Scenario('test','test',tuple(packets),tuple((p.packet_id,tuple(outcomes)) for p in packets))

    def environment(self, variant, scenario=None):
        e=ConstraintEnvironment(self.c,variant,settings()); o,i=e.reset(scenario or self.scenario())
        return e,o,i

    def drain(self,e,o,i,actor=None):
        trajectory=[]
        while not i['terminated']:
            if actor:
                action,lp,value=actor.act(o)
            else:
                action=next((j for j in range(1,5) if o.action_mask[j]),0);lp=value=0
            nxt,r,done,truncated,_=e.step(action)
            trajectory.append(dict(observation=o,action=action,log_prob=lp,value=value,reward=r,terminated=done))
            self.assertFalse(truncated);o=nxt;i={'terminated':done}
        return e.report(),trajectory

    def test_matched_dimension_and_zero_padding(self):
        for v in VARIANTS:
            e,o,_=self.environment(v)
            self.assertEqual(len(o.features),35);self.assertEqual(o.features[-4:],(0.,)*4)
            self.assertEqual(o.features[:31],e.base._observation.features)

    def test_L0_preserves_original_mask(self):
        e,o,_=self.environment('L0',self.scenario(two=True))
        self.assertEqual(o.action_mask,e.base._observation.action_mask)

    def test_retry_guard_prevents_idle_at_last_reserve(self):
        e,o,_=self.environment('L1')
        self.assertFalse(o.action_mask[0]);self.assertTrue(o.action_mask[1])
        self.assertEqual(e.records[0]['candidates'][0]['H_now'],2)
        self.assertEqual(e.records[0]['candidates'][0]['H_skip'],1)

    def test_guard_does_not_let_debt_override_urgency(self):
        e,o,_=self.environment('L2_Z',self.scenario(two=True))
        e.ledger.vq.debts['f1']=Fraction(100)
        o=e._observe(e.base._observation)
        self.assertTrue(o.action_mask[1]);self.assertFalse(o.action_mask[2])

    def test_future_TB_outcomes_not_observed(self):
        for v in VARIANTS:
            _,a,_=self.environment(v,self.scenario(outcomes=(True,True)))
            _,b,_=self.environment(v,self.scenario(outcomes=(False,False)))
            self.assertEqual(a,b)

    def test_future_arrival_not_observed(self):
        for v in VARIANTS:
            _,a,_=self.environment(v,self.scenario())
            _,b,_=self.environment(v,self.scenario(future=True))
            self.assertEqual(a,b)

    def test_invalid_action_is_atomic_and_recorded(self):
        e,o,_=self.environment('L1');tick=e.base._sim.now
        with self.assertRaises(ValueError):e.step(0)
        self.assertEqual(e.base._sim.now,tick);self.assertEqual(len(e.invalid_actions),1)

    def test_state_slots_use_debt_not_shadow(self):
        e,o,_=self.environment('L2_Z');e.ledger.vq.debts['f0']=Fraction(9)
        o=e._observe(e.base._observation)
        self.assertEqual(o.features[-4],.9)
        e.ledger.vq.trajectory[-1]['R']=1000
        self.assertEqual(o,e._observe(e.base._observation))

    def test_reward_exact_and_success_delivery(self):
        for v in VARIANTS:
            e,o,i=self.environment(v);r,t=self.drain(e,o,i)
            self.assertEqual(r['metrics']['on_time'],1)
            self.assertEqual(r['mechanism_reward_sum'],1)
            self.assertEqual(r['packets']['a']['delivery_tick'],19200)

    def test_retry_delivery_and_deadline_equality(self):
        e,o,i=self.environment('L2_Z',self.scenario(outcomes=(False,True)))
        r,_=self.drain(e,o,i)
        self.assertEqual(r['packets']['a']['delivery_tick'],30720)
        self.assertTrue(r['packets']['a']['on_time'])

    def test_double_failure_keeps_denominator_and_debt(self):
        e,o,i=self.environment('L2_Z',self.scenario(outcomes=(False,False)))
        r,_=self.drain(e,o,i)
        self.assertEqual(r['metrics']['generated'],1);self.assertEqual(r['metrics']['on_time'],0)
        self.assertEqual(Fraction(r['vq_trajectory'][-1]['Z']['f0']),Fraction(9,10))

    def test_reset_clears_history(self):
        e,o,i=self.environment('L2_Z',self.scenario(outcomes=(False,False)));self.drain(e,o,i)
        o,_=e.reset(self.scenario(),seed=0)
        self.assertEqual(o.features[-4:],(0.,)*4);self.assertEqual(e.history.count['f0'],0)

    def test_idle_remains_legal_if_no_urgent_candidate(self):
        e,o,_=self.environment('L1',self.scenario(deadline=2))
        self.assertTrue(o.action_mask[0])

    def test_no_candidates_only_idle(self):
        s=Scenario('late','test',(PacketSpec('later',122880,self.c.deadline_ticks,20,'f','u'),),(('later',(True,True)),))
        _,o,_=self.environment('L1',s)
        self.assertEqual(o.action_mask,(True,False,False,False,False))

    def test_same_weights_all_arms_same_seed(self):
        self.assertEqual(len({ConstraintPPO(seed=7).parameter_digest() for _ in VARIANTS}),1)

    def test_original_PPO_update_is_inherited(self):
        self.assertIs(ConstraintPPO.update,PPO.update)

    def test_prior_changes_candidate_probability_without_network_change(self):
        e,o,_=self.environment('L0',self.scenario(two=True));actor=ConstraintPPO(seed=7)
        for parameter in actor.model.parameters():parameter.data.zero_()
        p=actor.probabilities(o)
        b=replace(o,features=o.features[:31]+(.9,0.,0.,0.))
        q=actor.probabilities(b)
        self.assertGreater(q[1],p[1]);self.assertLess(q[2],p[2])

    def test_deterministic_short_training_repeat(self):
        def run():
            actor=ConstraintPPO(seed=19);e,o,i=self.environment('L1',self.scenario(two=True))
            _,t=self.drain(e,o,i,actor);logs=actor.update(t)
            return actor.parameter_digest(),logs,[r['action'] for r in t]
        self.assertEqual(run(),run())

    def test_save_load_and_wrong_binding_rejected(self):
        actor=ConstraintPPO(seed=7);e,o,_=self.environment('L0')
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'last.pt';actor.save(path,{'x':'y'})
            loaded=ConstraintPPO.load(path,expected_bindings={'x':'y'})
            self.assertEqual(actor.parameter_digest(),loaded.parameter_digest())
            self.assertEqual(actor.probabilities(o),loaded.probabilities(o))
            with self.assertRaises(ValueError):ConstraintPPO.load(path,expected_bindings={'x':'z'})

    def test_history_information_differences_include_negative_case(self):
        examples=history_examples();self.assertTrue(all(examples['checks'].values()))
        self.assertIn('high_frequency_debt_vs_rate_counterexample',examples)

    def test_stress_has_heterogeneous_periods(self):
        ps=specs_for('mixed_period',64,'x');periods=[]
        for f in ('flow0','flow1','flow2'):
            ticks=[p.generation_tick for p in ps if p.flow_id==f]
            periods.append(ticks[1]-ticks[0])
        self.assertEqual(periods,[4*30720,6*30720,8*30720])

    def test_stress_joint_deadlines_and_recovery(self):
        ps=specs_for('overload_recovery',64,'x')
        before=[p for p in ps if p.flow_id=='flow1' and p.generation_tick<32*30720]
        after=[p for p in ps if p.flow_id=='flow1' and p.generation_tick>=32*30720]
        self.assertEqual(before[0].deadline_duration_ticks,30720)
        self.assertEqual(after[0].deadline_duration_ticks,61440)
        self.assertEqual(after[1].generation_tick-after[0].generation_tick,8*30720)

    def test_every_stress_has_full_physical_candidate_bound(self):
        from r20_6g_tsn.experiments.stage8_constraint_final import protocol
        for name in protocol()['stress_definition_names']:
            ps=specs_for(name,128,'x')
            self.assertLessEqual(max(sum(p.generation_tick<=t<p.generation_tick+p.deadline_duration_ticks for p in ps)
                                     for t in {p.generation_tick for p in ps}),3)

    def test_seed_level_interval_not_packet_level(self):
        x=paired([-.1,0,.1]);self.assertEqual(x['n'],3)
        self.assertLess(x['seed_level_t95'][0],0);self.assertGreater(x['seed_level_t95'][1],0)

    def test_history_does_not_claim_actual_delivery_labels(self):
        e,o,i=self.environment('L2_Z');r,_=self.drain(e,o,i)
        self.assertIn('proxy',r['history_label_scope']);self.assertFalse(r['shadow_in_actor_or_reward'])

    def test_fairness_keeps_failed_flow(self):
        e,o,i=self.environment('L1',self.scenario(two=True,outcomes=(False,False)));r,_=self.drain(e,o,i)
        m=flow_metrics(r);self.assertEqual(len(m['flows']),2)
        self.assertEqual(m['worst_flow_miss'],1);self.assertEqual(m['Jain_on_time'],0)


if __name__=='__main__':unittest.main()
