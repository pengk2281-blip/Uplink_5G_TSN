import copy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.mechanisms.vq_guidance import GuidanceEnvironment, MAPPING
from r20_6g_tsn.experiments.stage8_protocol import settings
from r20_6g_tsn.experiments.stage8_vq_guidance import counterfactuals, at_probe, finish_probe, protocol
from r20_6g_tsn.verification.validate_stage8_vq_guidance import independent_costs
from rl_training.vq_guidance_runtime import GuidancePPO, cost_returns, clipped_cost
from rl_training.constraint_final_runtime import ConstraintPPO


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        self.c=load_model_config()

    def scenario(self,outcomes=(True,True),future=False,two=False,deadline=1):
        packets=[PacketSpec('a',0,deadline*self.c.ticks_per_ms,20,'f0','u0')]
        if two:packets.append(PacketSpec('b',0,deadline*self.c.ticks_per_ms,20,'f1','u1'))
        if future:packets.append(PacketSpec('future',4*self.c.ticks_per_ms,self.c.deadline_ticks,20,'f2','u2'))
        return Scenario('unit','unit',tuple(packets),tuple((p.packet_id,outcomes) for p in packets))

    def env(self,v='G_Z',s=None):
        e=GuidanceEnvironment(self.c,v,settings());o,i=e.reset(s or self.scenario())
        return e,o,i

    def drain(self,e,o,i,actor=None):
        trajectory=[]
        while not i['terminated']:
            a,lp,value=actor.act(o) if actor else (next((j for j in range(1,5) if o.action_mask[j]),0),0.,0.)
            nxt,r,done,truncated,info=e.step(a)
            self.assertFalse(truncated)
            trajectory.append(dict(observation=o,action=a,log_prob=lp,value=value,reward=r,
                constraint_cost=info['constraint_cost'],terminated=done))
            o=nxt;i={'terminated':done}
        return e.report(),trajectory

    def test_matched_35_dims(self):
        for v in MAPPING:
            e,o,_=self.env(v);self.assertEqual(len(o.features),35)
            self.assertEqual(o.features[:31],e.base._observation.features)

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):self.env('VQ_MAGIC')

    def test_future_outcomes_not_seen(self):
        for v in MAPPING:
            _,a,_=self.env(v,self.scenario());_,b,_=self.env(v,self.scenario((False,False)))
            self.assertEqual(a,b)

    def test_future_arrivals_not_seen(self):
        for v in MAPPING:
            _,a,_=self.env(v,self.scenario());_,b,_=self.env(v,self.scenario(future=True))
            self.assertEqual(a,b)

    def test_invalid_mask_atomic(self):
        e,o,_=self.env();tick=e.base._sim.now
        with self.assertRaises(ValueError):e.step(0)
        self.assertEqual(e.base._sim.now,tick);self.assertFalse(e.cost_steps)

    def test_reachability_still_first(self):
        e,o,_=self.env('G_Z',self.scenario(two=True))
        self.assertFalse(o.action_mask[0]);self.assertTrue(o.action_mask[1]);self.assertTrue(o.action_mask[2])
        self.assertEqual(e.inner.records[0]['candidates'][0]['H_now'],2)

    def test_success_reward_exact(self):
        e,o,i=self.env();r,_=self.drain(e,o,i)
        self.assertEqual(r['metrics']['on_time'],1);self.assertEqual(r['mechanism_reward_sum'],1)
        self.assertEqual(independent_costs(r),1)

    def test_deadline_equality_is_not_miss(self):
        e,o,i=self.env(s=self.scenario((False,True)));r,_=self.drain(e,o,i)
        self.assertEqual(r['packets']['a']['delivery_tick'],30720)
        self.assertEqual(r['proxy_settlements'][0]['M'],0);independent_costs(r)

    def test_double_failure_keeps_denominator(self):
        e,o,i=self.env(s=self.scenario((False,False)));r,_=self.drain(e,o,i)
        self.assertEqual(r['metrics']['generated'],1);self.assertEqual(r['proxy_settlements'][0]['M'],1)
        self.assertEqual(r['proxy_settlements'][0]['Z_after'],'9/10')

    def test_first_failure_weight_before_is_zero(self):
        e,o,i=self.env(s=self.scenario((False,False)));r,_=self.drain(e,o,i)
        self.assertEqual(r['guidance_cost_rows'][0]['weight_before'],'0')
        self.assertEqual(r['constraint_cost_total'],'0')

    def test_sameflow_second_failure_has_debt_cost(self):
        packets=(PacketSpec('a',0,30720),PacketSpec('b',4*30720,30720))
        e,o,i=self.env(s=Scenario('two','test',packets,(('a',(False,False)),('b',(False,False)))))
        r,_=self.drain(e,o,i);self.assertEqual(r['guidance_cost_rows'][1]['weight_before'],'9/10')
        self.assertEqual(Fraction(r['guidance_cost_rows'][1]['cost']),Fraction(81,100));independent_costs(r)

    def test_debt_success_releases_cost(self):
        packets=(PacketSpec('a',0,30720),PacketSpec('b',4*30720,30720))
        e,o,i=self.env(s=Scenario('two','test',packets,(('a',(False,False)),('b',(True,True)))))
        r,_=self.drain(e,o,i);self.assertEqual(Fraction(r['guidance_cost_rows'][1]['cost']),-Fraction(9,100))

    def test_E_C_prebatch_weights(self):
        packets=(PacketSpec('a',0,30720),PacketSpec('b',4*30720,30720))
        s=Scenario('two','test',packets,(('a',(False,False)),('b',(True,True))))
        for v,w in (('G_E','1/4'),('G_C','1')):
            e,o,i=self.env(v,s);r,_=self.drain(e,o,i)
            self.assertEqual(r['guidance_cost_rows'][1]['weight_before'],w);independent_costs(r)

    def test_reset_clears_debt_cost(self):
        e,o,i=self.env(s=self.scenario((False,False)));self.drain(e,o,i)
        e.reset(self.scenario());self.assertFalse(e.cost_rows);self.assertFalse(e.cost_steps)
        self.assertEqual(e.initial_cost,0)

    def test_cost_no_duplicate_settlement(self):
        e,o,i=self.env();r,_=self.drain(e,o,i)
        self.assertEqual(len(e.seen),1);self.assertEqual(independent_costs(r),1)
        corrupted=copy.deepcopy(r);corrupted['guidance_cost_rows'].append(corrupted['guidance_cost_rows'][0])
        with self.assertRaises(ValueError):independent_costs(corrupted)

    def test_causal_rejection_future_cost(self):
        e,o,i=self.env();self.drain(e,o,i)
        e.history.cursor=0;e.seen=set();e.cost_rows=[]
        with self.assertRaises(ValueError):e._consume(0)

    def test_delayed_cost_credit_un_discounted(self):
        self.assertEqual(cost_returns([0,0,.9],[False,False,True]),[.9,.9,.9])

    def test_cost_credit_episode_boundary(self):
        self.assertEqual(cost_returns([1,2,3],[True,False,True]),[1,5,3])

    def test_cost_requires_drain(self):
        with self.assertRaises(ValueError):cost_returns([1],[False])

    def test_cost_clipping_uses_max(self):
        self.assertAlmostEqual(clipped_cost(1.5,2),3)
        self.assertAlmostEqual(clipped_cost(.5,2),1.8)
        self.assertAlmostEqual(clipped_cost(1.5,-2),-2.2)
        self.assertAlmostEqual(clipped_cost(.5,-2),-1)

    def test_all_arms_init_identical(self):
        self.assertEqual(len({GuidancePPO(seed=7,variant=v).parameter_digest() for v in MAPPING}),1)

    def test_control_update_exactly_old_PPO(self):
        def run(new):
            actor=GuidancePPO(seed=19,variant='OLD_Z') if new else ConstraintPPO(seed=19)
            e,o,i=self.env('OLD_Z',self.scenario(two=True,deadline=2));_,trajectory=self.drain(e,o,i,actor)
            logs=actor.update(trajectory)
            return actor.parameter_digest(),logs,[r['action'] for r in trajectory]
        self.assertEqual(run(True),run(False))

    def test_guided_short_training_repeat(self):
        def run():
            actor=GuidancePPO(seed=19,variant='G_Z')
            e,o,i=self.env('G_Z',self.scenario(two=True,deadline=2));_,t=self.drain(e,o,i,actor)
            logs=actor.update(t)
            return actor.parameter_digest(),logs,[r['action'] for r in t]
        self.assertEqual(run(),run())

    def test_explicit_cost_changes_update_with_same_features(self):
        original=GuidancePPO(seed=7,variant='OLD_Z')
        e,o,i=self.env('OLD_Z',self.scenario(two=True,deadline=2))
        _,t=self.drain(e,o,i,original)
        # Runtime unit fixture: identical sampled observations/rewards; a delayed
        # synthetic cost isolates the objective channel, not an environment claim.
        for k,row in enumerate(t):row['constraint_cost']=.9 if k==len(t)//2 else 0.
        control=GuidancePPO(seed=7,variant='OLD_Z');control.update(t)
        guided=GuidancePPO(seed=7,variant='G_Z');logs=guided.update(t)
        self.assertNotEqual(control.parameter_digest(),guided.parameter_digest())
        self.assertGreater(logs[0]['max_abs_cost_advantage'],0)

    def test_constant_terminal_cost_has_zero_centered_credit(self):
        returns=cost_returns([0,0,.9],[False,False,True])
        mean=sum(returns)/len(returns)
        self.assertEqual([r-mean for r in returns],[0,0,0])
        # Documented MC episode-baseline limitation; not proof all credit optimal.

    def test_checkpoint_binding_and_loading(self):
        actor=GuidancePPO(seed=7,variant='G_Z');_,o,_=self.env()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'last.pt';actor.save(path,{'variant':'G_Z','a':'b'})
            restored=GuidancePPO.load(path,expected_bindings={'variant':'G_Z','a':'b'})
            self.assertEqual(actor.parameter_digest(),restored.parameter_digest())
            self.assertEqual(actor.probabilities(o),restored.probabilities(o))
            with self.assertRaises(ValueError):GuidancePPO.load(path,expected_bindings={'variant':'G_E','a':'b'})

    def test_real_counterfactual_cost_changes_choice(self):
        c=counterfactuals();self.assertTrue(c['passed'],c['checks'])

    def test_high_debt_reduces_worst_flow_at_same_throughput(self):
        a=finish_probe(0,0);b=finish_probe(0,1)
        self.assertEqual(a['new_actual_reward'],b['new_actual_reward'])
        self.assertLess(a['flow']['worst_flow_miss'],b['flow']['worst_flow_miss'])

    def test_queue_rate_lemma_and_drift(self):
        z=Fraction(0);s=Fraction(0)
        for m in (0,1,1,0,0,0,0,1):
            g=Fraction(m)-Fraction(1,10);zp=max(Fraction(0),z+g)
            self.assertLessEqual((zp*zp-z*z)/2,z*g+g*g/2)
            s+=g;z=zp;self.assertLessEqual(s,z)

    def test_proxy_equivalence_sufficient_timing_conditions(self):
        w=self.c.windows;gaps=[w[1].start_tick-w[0].start_tick,
            self.c.calendar_period_ticks+w[0].start_tick-w[1].start_tick]
        self.assertGreater(min(gaps),2*self.c.cqf_cycle_ticks)
        self.assertLess(self.c.feedback_ticks,self.c.forwarding_ticks+self.c.cqf_cycle_ticks)

    def test_budget_and_Z_definition_frozen(self):
        p=protocol();self.assertEqual(p['episodes'],21);self.assertEqual(p['tradeoff_V'],'1')
        self.assertEqual(p['epsilon'],'0.1');self.assertFalse(p['Z_definition_change'])
        self.assertFalse(p['reachability_change']);self.assertFalse(p['G8_auto_open'])


if __name__=='__main__':unittest.main()
