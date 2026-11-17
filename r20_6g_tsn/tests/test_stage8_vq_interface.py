import copy
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
import math
from r20_6g_tsn.mechanisms.vq_interface import pressure,local_cost_model,InterfaceEnvironment,packet_credit
from r20_6g_tsn.mechanisms.constraint_active import ActiveEnvironment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from rl_training.vq_interface_runtime import InterfacePPO,credit_values,control_variate_checks


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.c=load_model_config()

    def scenario(self,seq=(True,True),future=False):
        ps=[PacketSpec('p0',0,2*30720,20,'f0','u0'),PacketSpec('p1',0,2*30720,20,'f1','u1')]
        if future: ps.append(PacketSpec('future',4*30720,30720,20,'f2','u2'))
        return Scenario('unit_interface','unit',tuple(ps),tuple((p.packet_id,seq) for p in ps))

    def model_record(self,weights=(4.,1.),h=(2,1)):
        return dict(mask=[False,True,True,False,False],candidates=[
            dict(action=j+1,pressure=pressure(w),H_now=h[0],H_skip=h[1],epsilon='.1') for j,w in enumerate(weights)])

    def run_episode(self,actor=None,s=None):
        e=InterfaceEnvironment(self.c,'L2_Z',{'f0':'.1','f1':'.2'});o,i=e.reset(s or self.scenario());tr=[]
        while not i['terminated']:
            before=copy.deepcopy(e.records[-1]); ps=actor.probabilities(o) if actor else tuple(float(k==next(j for j,x in enumerate(o.action_mask) if x)) for k in range(5))
            a,lp,v=actor.act(o) if actor else (ps.index(1.),0.,0.)
            n,r,done,_,extra=e.step(a)
            tr.append(dict(observation=o,action=a,log_prob=lp,value=v,reward=r,
                increments=extra['constraint_increments'],weights=extra['decision_multipliers'],terminated=done,
                q_actions=before['q_actions'],known_fixed_cost=before['known_fixed_cost'],probabilities=ps))
            o=n;i={'terminated':done}
        return e.report(),tr

    def test_pressure_preserves_order(self): self.assertEqual(sorted([0,1,9,100],key=pressure),[0,1,9,100])
    def test_pressure_zero(self): self.assertEqual(pressure(0),0.)
    def test_pressure_extreme_finite(self): self.assertLess(pressure(1e100),231)
    def test_invalid_pressure(self):
        for x in [-1,float('inf'),float('nan')]:
            with self.assertRaises(ValueError): pressure(x)
    def test_pressure_cannot_remove_rate_scaling(self): self.assertGreater(pressure(10),pressure(1))
    def test_high_debt_with_help_preferred(self):
        q=local_cost_model(self.model_record(),.1);self.assertLess(q[1],q[2])
    def test_swap_debt_swaps_preference(self):
        q=local_cost_model(self.model_record((1.,4.)),.1);self.assertGreater(q[1],q[2])
    def test_high_debt_without_H_change_no_bias(self):
        q=local_cost_model(self.model_record(h=(2,2)),.1);self.assertEqual(q[1],q[2])
    def test_no_failure_no_retry_reserve_preference(self):
        q=local_cost_model(self.model_record(),0.);self.assertEqual(q[1],q[2])
    def test_future_outcomes_not_interface(self):
        a=InterfaceEnvironment(self.c,'L2_Z',{});b=InterfaceEnvironment(self.c,'L2_Z',{})
        self.assertEqual(a.reset(self.scenario())[0],b.reset(self.scenario((False,False)))[0])
        self.assertEqual(a.records,b.records)
    def test_future_arrivals_not_interface(self):
        a=InterfaceEnvironment(self.c,'L2_Z',{});b=InterfaceEnvironment(self.c,'L2_Z',{})
        self.assertEqual(a.reset(self.scenario())[0],b.reset(self.scenario(future=True))[0]);self.assertEqual(a.records,b.records)
    def test_H_mask_unchanged(self):
        a=InterfaceEnvironment(self.c,'L2_Z',{});b=ActiveEnvironment(self.c,'L2_Z',{})
        x,_=a.reset(self.scenario());y,_=b.reset(self.scenario())
        while not a.base.terminated:
            self.assertEqual(x.action_mask,y.action_mask);act=next(j for j,k in enumerate(x.action_mask) if k)
            x=a.step(act)[0];y=b.step(act)[0]
    def test_invalid_action_not_repaired(self):
        e=InterfaceEnvironment(self.c,'L2_Z',{});e.reset(self.scenario())
        with self.assertRaises(ValueError):e.step(4)
    def test_raw_debt_unchanged(self):
        a=InterfaceEnvironment(self.c,'L2_Z',{});b=ActiveEnvironment(self.c,'L2_Z',{})
        x,_=a.reset(self.scenario((False,False)));y,_=b.reset(self.scenario((False,False)))
        while not a.base.terminated:
            act=next(j for j,k in enumerate(x.action_mask) if k);x=a.step(act)[0];y=b.step(act)[0]
        self.assertEqual(a.ledger.rows,b.ledger.rows)
    def test_packet_credit_conserves_cost(self):
        r,tr=self.run_episode(s=self.scenario((False,False)));rows=packet_credit(r)
        self.assertEqual(len(rows),2);self.assertEqual(sum(Fraction(x['g']) for x in rows),Fraction(17,10))
    def test_credit_never_before_deadline(self):
        r,_=self.run_episode();self.assertTrue(all(x['reported_at_tick']>=x['deadline_tick'] for x in packet_credit(r)))
    def test_success_not_labeled_miss(self):
        r,_=self.run_episode();self.assertTrue(all(x['miss']==0 for x in packet_credit(r)))
    def test_return_keeps_indirect_future_cost(self):
        tr=[dict(terminated=False,increments={},weights={'future':2.},q_actions=[0.],known_fixed_cost=0.,probabilities=[1.],action=0),
            dict(terminated=True,increments={'future':.9},weights={'future':2.},q_actions=[0.],known_fixed_cost=0.,probabilities=[1.],action=0)]
        self.assertEqual(credit_values(tr)[0],[1.8,1.8])
    def test_control_variate_gradient_identity(self):
        result=control_variate_checks();self.assertTrue(result['corrected_identity']);self.assertTrue(result['uncorrected_biased'])
    def test_control_variate_not_guaranteed_variance_reduction(self):
        # Two equally likely actions, score vectors +/- .5. Exact q=G eliminates
        # sampling variance; an inverted q increases it. No monotonic promise.
        G=[1.,0.];scores=[.5,-.5]
        variance=lambda q:sum((scores[i]*(G[i]-q[i]))**2 for i in range(2))/2-(sum(scores[i]*(G[i]-q[i]) for i in range(2))/2)**2
        self.assertEqual(variance(G),0.);self.assertGreater(variance([-1.,0.]),variance([0.,0.]))
    def test_same_initial_network_all_arms(self):
        self.assertEqual(len({InterfacePPO(seed=7,arm=a).parameter_digest() for a in ['L1','L2_Z','L2_E','L2_C']}),1)
    def test_training_repeat_and_reload(self):
        def run():
            a=InterfacePPO(seed=7);_,tr=self.run_episode(a);logs=a.update(tr);return a,logs
        a,logs=run();b,_=run();self.assertEqual(a.parameter_digest(),b.parameter_digest())
        self.assertTrue(all(math.isfinite(x['loss']) for x in logs))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'last.pt';a.save(path,{'unit':1});new=InterfacePPO.load(path,expected_bindings={'unit':1})
            self.assertEqual(a.parameter_digest(),new.parameter_digest())
            with self.assertRaises(ValueError):InterfacePPO.load(path,expected_bindings={'unit':2})

if __name__=='__main__': unittest.main()
