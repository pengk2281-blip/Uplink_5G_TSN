import copy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.mechanisms.constraint_active import ActiveEnvironment,DeadlineLedger,ARMS,label_conditions
from r20_6g_tsn.mechanisms.virtual_service import CausalSnapshot,KnownPacket
from r20_6g_tsn.experiments.stage8_constraint_active import make_case,rollout,counterfactuals,freedom,protocol,summary
from r20_6g_tsn.verification.validate_stage8_constraint_active import independent
from rl_training.constraint_active_runtime import ActivePPO,per_flow_returns,dynamic_advantages


class ActiveConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=load_model_config()

    def small(self,two=False,outcomes=(True,True),future=False):
        ps=[PacketSpec('p0',0,2*30720,20,'f0','u0')]
        if two:ps.append(PacketSpec('p1',0,2*30720,20,'f1','u1'))
        if future:ps.append(PacketSpec('future',4*30720,30720,20,'f2','u2'))
        return Scenario('unit','unit',tuple(ps),tuple((p.packet_id,outcomes) for p in ps))

    def report(self,arm='L2_Z',s=None):return rollout(s or self.small(),self.c,{'f0':'.1','f1':'.3'},arm)[0]

    def test_39_dimensions_matched(self):
        for arm in ARMS:
            e=ActiveEnvironment(self.c,arm,{});o,_=e.reset(self.small());self.assertEqual(len(o.features),39)

    def test_same_network_initialization(self):
        self.assertEqual(len({ActivePPO(seed=7,arm=a).parameter_digest() for a in ARMS}),1)

    def test_unknown_arm_rejected(self):
        with self.assertRaises(ValueError):ActiveEnvironment(self.c,'unknown',{})

    def test_epsilon_range(self):
        for value in ('0','1','-1','2'):
            with self.assertRaises(ValueError):DeadlineLedger(self.c,{'f0':value})

    def test_invalid_spacing_rejected(self):
        with self.assertRaises(ValueError):DeadlineLedger(replace(self.c,cqf_cycle_ticks=10000),{})

    def test_heterogeneous_debt_growth(self):
        l=DeadlineLedger(self.c,{'a':'.1','b':'.3'})
        ps=tuple(KnownPacket(f'{f}{i}',f,0,10,20) for f in ('a','b') for i in range(10))
        l.advance(CausalSnapshot(10,ps,()))
        self.assertEqual(l.Z['a'],9);self.assertEqual(l.Z['b'],7)

    def test_nonnegative_and_recovery(self):
        r=self.report();self.assertEqual(r['final_debt']['f0'],'0')

    def test_deadline_no_double_settlement(self):
        l=DeadlineLedger(self.c,{});s=CausalSnapshot(10,(KnownPacket('p','f',0,10,20),),())
        l.advance(s);l.advance(s);self.assertEqual(len(l.rows),1)

    def test_future_generation_rejected(self):
        with self.assertRaises(ValueError):DeadlineLedger(self.c,{}).advance(CausalSnapshot(0,(KnownPacket('p','f',1,10,20),),()))

    def test_clock_reversal_rejected(self):
        l=DeadlineLedger(self.c,{});l.advance(CausalSnapshot(10,(),()))
        with self.assertRaises(ValueError):l.advance(CausalSnapshot(9,(),()))

    def test_future_outcomes_not_state(self):
        a=ActiveEnvironment(self.c,'L2_Z',{});b=ActiveEnvironment(self.c,'L2_Z',{})
        self.assertEqual(a.reset(self.small(outcomes=(True,True)))[0],b.reset(self.small(outcomes=(False,False)))[0])

    def test_future_arrivals_not_state(self):
        a=ActiveEnvironment(self.c,'L2_Z',{});b=ActiveEnvironment(self.c,'L2_Z',{})
        self.assertEqual(a.reset(self.small())[0],b.reset(self.small(future=True))[0])

    def test_no_cost_before_deadline(self):
        e=ActiveEnvironment(self.c,'L2_Z',{});o,_=e.reset(self.small())
        self.assertEqual(e.ledger.rows,[]);self.assertTrue(all(Fraction(x)==0 for x in e.records[-1]['weights'].values()))

    def test_invalid_action_atomic(self):
        e=ActiveEnvironment(self.c,'L1',{});o,_=e.reset(self.small());before=e.base._sim.now
        with self.assertRaises(ValueError):e.step(4)
        self.assertEqual(e.base._sim.now,before)

    def test_controls_history_zero(self):
        for arm in ('L0','L1'):
            r=self.report(arm,self.small(outcomes=(False,False)))
            self.assertTrue(all(x==0 for o in r['active_observations'] for x in o['features'][31:35]))

    def test_public_sla_equal_across_arms(self):
        values=[]
        for arm in ARMS:
            e=ActiveEnvironment(self.c,arm,{'f0':'.1','f1':'.3'});o,_=e.reset(self.small(two=True));values.append(o.features[35:])
        self.assertEqual(len(set(values)),1)

    def test_double_failure_denominator(self):
        r=self.report(s=self.small(outcomes=(False,False)));self.assertEqual(r['metrics']['generated'],1);self.assertEqual(r['metrics']['on_time'],0)
        self.assertEqual(r['proxy_settlements'][0]['M'],1)

    def test_first_success_labels(self):
        r=self.report();self.assertEqual(r['metrics']['on_time'],1);self.assertEqual(r['proxy_settlements'][0]['M'],0)

    def test_retry_labels(self):
        r=self.report(s=self.small(outcomes=(False,True)));self.assertEqual(r['metrics']['on_time'],1);self.assertEqual(r['proxy_settlements'][0]['M'],0)

    def test_deadline_equality(self):
        s=Scenario('equal','unit',(PacketSpec('p',0,19200,20,'f0','u0'),),(('p',(True,True)),))
        r=self.report(s=s);self.assertEqual(r['metrics']['on_time'],1);self.assertEqual(r['proxy_settlements'][0]['M'],0)

    def test_late_not_rewarded(self):
        s=Scenario('late','unit',(PacketSpec('p',0,19199,20,'f0','u0'),),(('p',(True,True)),))
        r=self.report(s=s);self.assertEqual(r['rl_reward_sum'],0);self.assertEqual(r['proxy_settlements'][0]['M'],1)

    def test_full_drain_before_reset(self):
        e=ActiveEnvironment(self.c,'L1',{});e.reset(self.small())
        with self.assertRaises(ValueError):e.reset(self.small())

    def test_returns_complete_drain(self):
        with self.assertRaises(ValueError):per_flow_returns([{'terminated':False}])

    def test_constant_tail_cost_not_centered_away(self):
        tr=[dict(terminated=False,increments={},weights={'f':2.}),dict(terminated=True,increments={'f':.9},weights={'f':2.})]
        adv,returns=dynamic_advantages(tr,{})
        self.assertEqual(adv,[1.8,1.8]);self.assertEqual(returns,[{'f':.9},{'f':.9}])

    def test_preaction_weights_not_postdebt(self):
        tr=[dict(terminated=True,increments={'f':.9},weights={'f':0.})]
        self.assertEqual(dynamic_advantages(tr,{})[0],[0.])

    def test_perflow_returns_not_mixed(self):
        tr=[dict(terminated=False,increments={'a':.9},weights={}),dict(terminated=True,increments={'b':-.3},weights={})]
        self.assertEqual(per_flow_returns(tr),[{'a':.9,'b':-.3},{'b':-.3}])

    def test_past_baseline_only(self):
        tr=[dict(terminated=True,increments={'f':.9},weights={'f':2.})]
        self.assertEqual(dynamic_advantages(tr,{'f':.4})[0],[1.])

    def test_counterfactual_structural_checks(self):self.assertTrue(counterfactuals()['passed'])

    def test_all_core_no_failure_timing_feasible(self):
        for name in protocol()['primary_templates']:
            s,t=make_case(name,16,1,no_failures=True);r,_=rollout(s,self.c,t,'L1')
            self.assertEqual(r['metrics']['generated'],r['metrics']['on_time'],name)

    def test_constraint_active_multicandidate(self):
        for name in protocol()['primary_templates']:
            s,t=make_case(name,16,1,no_failures=True);r,_=rollout(s,self.c,t,'L1')
            self.assertGreaterEqual(freedom(r)['fraction_of_nonempty'],.25,name)

    def test_independent_mask_and_residual(self):
        self.assertTrue(independent(self.report(s=self.small(two=True)),self.c)['passed'])

    def test_tampered_debt_rejected(self):
        r=self.report();r['proxy_settlements'][0]['Z_after']='99'
        with self.assertRaises(ValueError):independent(r,self.c)

    def test_tampered_multiplier_rejected(self):
        r=self.report();r['active_observations'][0]['weights']['f0']='9'
        with self.assertRaises(ValueError):independent(r,self.c)

    def test_checkpoint_roundtrip(self):
        actor=ActivePPO(seed=19,arm='L2_Z');e=ActiveEnvironment(self.c,'L2_Z',{});o,_=e.reset(self.small())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'last.pt';actor.save(path,{'x':1});new=ActivePPO.load(path,expected_bindings={'x':1})
            self.assertEqual(actor.parameter_digest(),new.parameter_digest());self.assertEqual(actor.probabilities(o),new.probabilities(o))
            with self.assertRaises(ValueError):ActivePPO.load(path,expected_bindings={'x':2})

    def test_seed_short_training_repeat(self):
        def run():
            actor=ActivePPO(seed=42,arm='L2_Z');e=ActiveEnvironment(self.c,'L2_Z',{});o,i=e.reset(self.small(two=True));tr=[]
            while not i['terminated']:
                a,lp,v=actor.act(o);n,r,done,_,extra=e.step(a)
                tr.append(dict(observation=o,action=a,log_prob=lp,value=v,reward=r,weights=extra['decision_multipliers'],increments=extra['constraint_increments'],terminated=done));o=n;i={'terminated':done}
            actor.update(tr);return actor.parameter_digest(),actor.past_baseline
        self.assertEqual(run(),run())

    def test_budget_stop_no_search(self):
        p=protocol();self.assertEqual(p['episodes'],24);self.assertEqual(len(p['seeds']),5);self.assertFalse(p['G8_automatic']);self.assertFalse(p['shadow'])

if __name__=='__main__':unittest.main()
