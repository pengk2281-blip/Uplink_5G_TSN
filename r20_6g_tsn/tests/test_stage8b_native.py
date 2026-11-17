import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from r20_6g_tsn.mechanisms.vq_native import NativeEnvironment,with_signals,multiplier
from r20_6g_tsn.mechanisms.constraint_active import ActiveEnvironment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.verification.validate_stage8_constraint_active import independent
from r20_6g_tsn.experiments.run_stage8 import normalized
from rl_training.vq_native_runtime import NativeRL,parameter_path_check,permutation_observation
from rl_training.constraint_active_runtime import per_flow_returns


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=load_model_config()

    def scenario(self,seq=(True,True),future=False,deadline=61440):
        ps=[PacketSpec('p0',0,deadline,20,'f0','u0'),PacketSpec('p1',0,61440,20,'f1','u1')]
        if future:ps.append(PacketSpec('future',122880,30720,20,'f2','u2'))
        return Scenario('native_unit','unit',tuple(ps),tuple((p.packet_id,seq) for p in ps))

    def env(self,scenario=None,c=None,targets=None):
        e=NativeEnvironment(c or self.c,'L2_Z',targets or {'f0':'.1','f1':'.2'})
        o,_=e.reset(scenario or self.scenario());return e,o

    def run_episode(self,actor=None,seq=(True,True)):
        e,o=self.env(self.scenario(seq));tr=[]
        while not e.base.terminated:
            if actor:a,lp,v,aux=actor.act(o)
            else:a,lp,v,aux=next(j for j,k in enumerate(o.action_mask) if k),0.,0.,{}
            n,r,done,_,extra=e.step(a)
            tr.append(dict(observation=o,action=a,log_prob=lp,value=v,aux=aux,reward=r,terminated=done,
                increments=extra['constraint_increments'],weights={f:multiplier(w) for f,w in extra['decision_multipliers'].items()}))
            o=n
        return e,tr

    def test_dimensions(self):
        _,o=self.env();self.assertEqual((len(o.features),len(o.cost_features),len(o.candidate_features)),(31,39,4))
        self.assertTrue(all(len(x)==17 for x in o.candidate_features))
    def test_encoder_contains_no_debt(self):
        _,o=self.env();p=with_signals(o,(50,0,0,0));self.assertEqual(o.candidate_features,p.candidate_features)
    def test_slow_mapping_finite_ordered(self):
        self.assertEqual(multiplier(0),0);self.assertLess(multiplier(1),multiplier(100))
        self.assertTrue(math.isfinite(multiplier(1e100)))
    def test_invalid_slow_signal(self):
        for z in [-1,math.nan,math.inf]:
            with self.assertRaises(ValueError):multiplier(z)
    def test_case1_two_reachable_debt_different(self):
        _,o=self.env();a=NativeRL(seed=7);p=a.probabilities(o)
        q=a.probabilities(with_signals(o,(5,0,0,0)));self.assertGreater(q[1],p[1])
    def test_case2_high_debt_unrepayable(self):
        _,o=self.env();o=replace(o,repayability=(0.,)+o.repayability[1:]);a=NativeRL(seed=7)
        self.assertEqual(a.probabilities(o),a.probabilities(with_signals(o,(100,0,0,0))))
    def test_case3_low_debt_last_retry_protected(self):
        _,o=self.env(self.scenario(deadline=30720));a=NativeRL(seed=7)
        self.assertEqual(a.probabilities(with_signals(o,(0,100,0,0)))[1],1.)
        self.assertEqual(o.repayability[1],0.)
    def test_case4_high_debt_cannot_override_H(self):
        _,o=self.env(self.scenario(deadline=30720));a=NativeRL(seed=7)
        self.assertEqual(a.probabilities(with_signals(o,(0,1e6,0,0)))[2],0.)
    def test_case5_same_H_different_debt(self):
        _,o=self.env();a=NativeRL(seed=42)
        left=a.probabilities(with_signals(o,(50,0,0,0)));right=a.probabilities(with_signals(o,(0,50,0,0)))
        self.assertGreater(left[1],left[2]);self.assertGreater(right[2],right[1])
    def test_case6_same_Z_different_H(self):
        _,long=self.env();_,short=self.env(self.scenario(deadline=30720));a=NativeRL(seed=42)
        self.assertNotEqual(long.action_mask,short.action_mask)
        self.assertEqual(a.probabilities(with_signals(short,(2,2,0,0)))[1],1.)
    def test_case7_EWMA_Z_rank_difference(self):
        _,o=self.env();a=NativeRL(seed=42)
        z=a.probabilities(with_signals(o,(20,0,0,0)));ewma=a.probabilities(with_signals(o,(0,.8,0,0)))
        self.assertGreater(z[1],ewma[1]);self.assertGreater(ewma[2],a.probabilities(o)[2])
    def test_case8_debt_retained_then_repaid(self):
        # Unchanged recurrence; recovery does not erase past debt immediately.
        z=Fraction(0)
        for g in [Fraction(9,10)]*3+[Fraction(-1,10)]:z=max(0,z+g)
        self.assertEqual(z,Fraction(26,10))
        _,o=self.env();a=NativeRL(seed=7)
        self.assertGreater(a.probabilities(with_signals(o,(float(z),0,0,0)))[1],a.probabilities(o)[1])
    def test_monotonic_flow_total_multiple_packets(self):
        _,o=self.env();o=replace(o,candidate_flows=('f0','f0',None,None));a=NativeRL(seed=7)
        p=a.probabilities(o);q=a.probabilities(with_signals(o,(3,3,0,0)))
        self.assertGreater(q[1]+q[2],p[1]+p[2])
    def test_single_action_forced_debt_no_effect(self):
        _,o=self.env();o=replace(o,action_mask=(False,True,False,False,False));a=NativeRL(seed=7)
        self.assertEqual(a.probabilities(o),a.probabilities(with_signals(o,(100,0,0,0))))
    def test_no_candidate_padding_zero(self):
        _,o=self.env();self.assertEqual(o.candidate_features[2],(0.,)*17)
        self.assertEqual(o.repayability[2],0.);self.assertEqual(o.raw_signals[2],0.)
    def test_future_outcomes_not_actor_inputs(self):
        _,a=self.env(self.scenario());_,b=self.env(self.scenario((False,False)))
        self.assertEqual(a,b)
    def test_future_arrivals_not_actor_inputs(self):
        targets={'f0':'.1','f1':'.2','f2':'.2'}
        _,a=self.env(targets=targets);_,b=self.env(self.scenario(future=True),targets=targets);self.assertEqual(a,b)
    def test_nominal_p_not_actual_outcome(self):
        _,o=self.env();self.assertAlmostEqual(o.repayability[0],.9)
        _,allfail=self.env(c=replace(self.c,tb_failure_probability=Fraction(1)))
        self.assertEqual(allfail.repayability[0],0.)
    def test_H_and_event_chain_unchanged(self):
        e,o=self.env(self.scenario((False,True)));old=ActiveEnvironment(self.c,'L2_Z',e.targets)
        oo,_=old.reset(self.scenario((False,True)))
        while not e.base.terminated:
            self.assertEqual(o.action_mask,oo.action_mask);a=next(j for j,k in enumerate(o.action_mask) if k)
            o=e.step(a)[0];oo=old.step(a)[0]
        self.assertEqual(normalized(e.base.report()),normalized(old.base.report()));self.assertEqual(e.ledger.rows,old.ledger.rows)
    def test_all_misses_remain_raw_debt(self):
        e,_=self.run_episode(seq=(False,False));self.assertEqual(e.ledger.M['f0'],1);self.assertEqual(e.ledger.M['f1'],1)
        self.assertEqual(e.ledger.Z['f0'],Fraction(9,10))
    def test_proxy_settlement_independently_matches(self):
        e,_=self.run_episode(seq=(False,True));self.assertTrue(independent(e.report(),self.c)['passed'])
    def test_full_drain_required(self):
        a=NativeRL();
        with self.assertRaises(ValueError):a.update([])
    def test_returns_preserve_delayed_indirect_cost(self):
        tr=[dict(terminated=False,increments={}),dict(terminated=True,increments={'f0':.9})]
        self.assertEqual(per_flow_returns(tr),[{'f0':.9},{'f0':.9}])
    def test_encoder_permutation_equivariance(self):
        _,o=self.env();a=NativeRL(seed=7);p=a.probabilities(o)
        q=a.probabilities(permutation_observation(o,(1,0,2,3)))
        self.assertAlmostEqual(p[0],q[0],places=6);self.assertAlmostEqual(p[1],q[2],places=6)
    def test_parameter_paths_disjoint_and_complete(self):self.assertTrue(parameter_path_check(NativeRL()))
    def test_rejected_action_not_silently_repaired(self):
        e,_=self.env()
        with self.assertRaises(ValueError):e.step(4)
    def test_training_repeat_reload_and_gradient_routing(self):
        def run():
            a=NativeRL(seed=7);_,tr=self.run_episode(a,seq=(False,True));logs=a.update(tr);return a,logs
        a,logs=run();b,other=run();self.assertEqual(a.parameter_digest(),b.parameter_digest());self.assertEqual(logs,other)
        self.assertEqual({r['branch'] for r in logs},{'fast','slow'})
        self.assertTrue(all(math.isfinite(r['loss']) for r in logs))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'last.pt';a.save(p,{'unit':1});new=NativeRL.load(p,expected_bindings={'unit':1})
            self.assertEqual(a.parameter_digest(),new.parameter_digest())
            with self.assertRaises(ValueError):NativeRL.load(p,expected_bindings={'unit':2})
    def test_four_flow_scope_explicit(self):
        e=NativeEnvironment(self.c,'L2_Z',{f'f{i}':'.1' for i in range(5)})
        with self.assertRaises(ValueError):e.reset(self.scenario())


if __name__=='__main__':unittest.main()
