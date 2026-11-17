"""Training-side risks: vector clocks, missing contracts, causal gradients, RNG."""
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest
from rl_training.stage8c4_runtime import torch,VectorCritic,DevelopmentActor,VectorLearner,gae,explained_variance,critic_features,parameter_hash
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from .common import PRE,read

class VectorTrainingTests(unittest.TestCase):
    def test_terminal_GAE_hand_calculation(self):
        a,r=gae(torch.tensor([0.,1.]),torch.tensor([0.,0.]),.9,.95)
        self.assertAlmostEqual(float(a[0]),.855);self.assertEqual(float(a[1]),1.)
    def test_distinct_vector_advantages(self):
        a,_=gae(torch.tensor([[1.,0.],[0.,2.]]),torch.zeros((2,2)),1.,1.)
        self.assertEqual(a.tolist(),[[1.,2.],[0.,2.]])
    def test_signed_cost_not_clipped(self):
        a,_=gae(torch.tensor([-.1,.9]),torch.zeros(2),1.,1.)
        self.assertAlmostEqual(float(a[0]),.8,places=6)
    def test_constant_target_EV_unidentified(self):self.assertIsNone(explained_variance([1,1],[0,0]))
    def test_EV_negative_not_hidden(self):self.assertLess(explained_variance([0,1],[1,0]),0)
    def test_A5_exact_frozen_forward(self):
        from rl_training.stage8c3c_actor import StructuredActor
        o,c,O=fixture(classes=('A','B'),y=(61440,0));a=DevelopmentActor('A5',42);b=StructuredActor(42)
        self.assertTrue(torch.equal(a(o,O,c)['scores'],b(o,O,c)['scores']))
        self.assertEqual(parameter_hash(a),parameter_hash(b))
    def test_guidance_has_no_gradient(self):
        o,c,O=fixture(classes=('A','B'),y=(61440,0));a=DevelopmentActor();out=a(o,O,c)
        self.assertFalse(out['guidance'].requires_grad);self.assertFalse(out['opportunity_X'].requires_grad)
    def test_utility_readout_has_gradient(self):
        o,c,O=fixture(deadlines=(61440,30720));a=DevelopmentActor();out=a(o,O,c)
        (out['utility'][0]-out['utility'][1]).backward();self.assertGreater(float(a.utility_head.weight.grad.norm()),0)
    def test_ClassB_availability_absent(self):
        o,c,O=fixture();v=VectorCritic()(o,O,c)
        self.assertFalse(v['time_mask'].any());self.assertTrue((v['availability']==0).all())
    def test_Y_gradient_only_A(self):
        o,c,O=fixture(classes=('A','B'));v=VectorCritic();out=v(o,O,c)
        out['availability'].retain_grad();out['availability'][out['time_mask']].sum().backward()
        self.assertEqual(out['availability'].grad.tolist(),[1.,0.])
    def test_B_only_Y_head_no_gradient(self):
        o,c,O=fixture();v=VectorCritic();out=v(o,O,c)
        (out['reward']+out['average'].sum()).backward()
        self.assertIsNone(v.availability_value.weight.grad)
    def test_three_critics_independent_readouts(self):
        o,c,O=fixture(classes=('A','B'));v=VectorCritic();out=v(o,O,c)
        (out['reward']+out['average'].sum()+out['availability'].sum()).backward()
        self.assertTrue(all(float(h.weight.grad.norm())>0 for h in (v.reward_value,v.average_value,v.availability_value)))
    def test_critic_separate_encoder(self):
        actor=DevelopmentActor();critic=VectorCritic()
        self.assertFalse(set(map(id,actor.parameters()))&set(map(id,critic.parameters())))
    def test_public_features_ignore_executor(self):
        o,c,O=fixture();features,_=critic_features(o,O,c)
        self.assertEqual(tuple(features.shape),(2,27));self.assertFalse(features.requires_grad)
    def test_B_y_mutation_rejected(self):
        o,c,O=fixture()
        with self.assertRaises(ValueError):replace(o,flows=(replace(o.flows[0],Y=F(1)),o.flows[1]))
    def test_flow_permutation_critic(self):
        o,c,O=fixture();v=VectorCritic();base=v(o,O,c)
        oo=replace(o,flows=o.flows[::-1]);op=replace(O,flow_ids=O.flow_ids[::-1],
            delta_X=tuple(row[::-1] for row in O.delta_X),delta_U=tuple(row[::-1] for row in O.delta_U))
        new=v(oo,op,c);self.assertTrue(torch.equal(base['average'].flip(0),new['average']))
    def test_A1_removes_only_guidance(self):
        o,c,O=fixture();a=DevelopmentActor('A1');out=a(o,O,c)
        self.assertEqual(out['guidance'].tolist(),[0.]*len(O.action_ids));self.assertEqual(out['action_mask'].tolist(),list(O.legal_mask))
    def test_control_dims_stable(self):
        o,c,O=fixture(classes=('A','B'))
        for kind in ('A2','A4'):
            out=DevelopmentActor(kind)(o,O,c);self.assertTrue(torch.isfinite(out['probabilities']).all())
    def test_seed_deterministic(self):self.assertEqual(parameter_hash(DevelopmentActor(seed=7)),parameter_hash(DevelopmentActor(seed=7)))
    def test_optimizer_multiplier_distinct_initial(self):
        l=VectorLearner('A5',42,read(PRE/'training_plan.json'));self.assertEqual(l.optimizer_multipliers,{})
    def test_checkpoint_RNG_and_parameters(self):
        l=VectorLearner('A5',7,read(PRE/'training_plan.json'));o,c,O=fixture()
        l.actor.action(l.actor(o,O,c),O)
        with tempfile.TemporaryDirectory() as d:
            l.save(Path(d)/'last.pt');new=VectorLearner.load(Path(d)/'last.pt')
            self.assertEqual(parameter_hash(new.actor),parameter_hash(l.actor))
            self.assertEqual(new.actor.action(new.actor(o,O,c),O),l.actor.action(l.actor(o,O,c),O))
    def test_checkpoint_no_overwrite(self):
        l=VectorLearner('A5',7,read(PRE/'training_plan.json'))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.pt';l.save(p)
            with self.assertRaises(FileExistsError):l.save(p)
    def test_EXTREME_debt_forward_finite(self):
        o,c,O=fixture(classes=('A','B'),z=(10**9,10**9),y=(10**15,0))
        self.assertTrue(torch.isfinite(DevelopmentActor()(o,O,c)['probabilities']).all())
    def test_readout_update_does_not_update_guidance(self):
        o,c,O=fixture();a=DevelopmentActor();g=a(o,O,c)['guidance'].clone();out=a(o,O,c)
        opt=torch.optim.Adam(a.parameters(),lr=.001);opt.zero_grad();(-out['utility'][0]).backward();opt.step()
        self.assertTrue(torch.equal(g,a(o,O,c)['guidance']))

if __name__=='__main__':unittest.main()
