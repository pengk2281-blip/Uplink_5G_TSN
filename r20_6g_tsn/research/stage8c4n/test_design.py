"""N1 tests never step an optimizer or consume a development training episode."""
import inspect
import unittest
from dataclasses import replace
from fractions import Fraction as F
from rl_training.stage8c4n_learning import torch
from .common import *
from .structure import safety,features,vq_target
from .runtime import run,teacher_label,summary
from ..stage8c3c.test_structured import fixture, MODEL
from ..stage8c4h.runtime import LeanReportedSimulator
from rl_training.stage8c4n_learning import Learner,pack,ce,phash

class DesignTests(unittest.TestCase):
    def test_split_by_configuration(self):
        c=read(CONFIG);self.assertFalse(set(c['train'])&set(c['validation']))
        self.assertEqual(len(set(c['train']+c['validation'])),6)
    def test_budget_and_controls(self):
        c=read(CONFIG);self.assertEqual(c['seeds'],[42,7,19]);self.assertEqual(c['episodes'],6)
        self.assertTrue({'B1','B2','B3','B4','B5','B3F','B6'}<=set(c['variants']))
    def test_H_matches_exact_adversarial(self):
        for deadlines in ((19200,61440),(30720,30720),(56400,61440),(245760,)*8):
            ob,ct,O=fixture(deadlines=deadlines,z=(F(3),)*len(deadlines))
            v=safety(MODEL,ob,ct)
            self.assertEqual(v.H,O.H);self.assertEqual(v.h_mask,O.legal_mask)
            teacher_label(MODEL,ob,ct,v)
    def test_retry_attempts(self):
        ob,ct,O=fixture(deadlines=(19200,61440),attempts=(1,0),z=(1,10**9))
        v=safety(MODEL,ob,ct);self.assertEqual(v.h_mask,O.legal_mask);self.assertEqual(sum(v.mask),1)
    def test_H_not_overridden_by_scores(self):
        ob,ct,_=fixture(deadlines=(19200,61440),z=(1,10**9))
        v=safety(MODEL,ob,ct);f,m=features(MODEL,ob,ct,v,'B4');x,p,mask=pack([dict(features=f,mask=m)])
        l=Learner('B4',42,read(CONFIG))
        logits=l.policy(x,p,mask)[0];self.assertTrue(all(torch.isneginf(logits[j]) for j,k in enumerate(m) if not k))
    def test_vanilla_information_ablated(self):
        ob,ct,_=fixture(z=(2,1));v=safety(MODEL,ob,ct)
        a,ma=features(MODEL,ob,ct,v,'B1');b,mb=features(MODEL,replace(ob,flows=tuple(replace(f,Z=F(10000)) for f in ob.flows)),ct,v,'B1')
        self.assertEqual(a,b);self.assertTrue(all(ma));self.assertTrue(all(r[16:]==[0]*11 for r in a))
    def test_H_control_no_VQ_feature(self):
        ob,ct,_=fixture();v=safety(MODEL,ob,ct);f,m=features(MODEL,ob,ct,v,'B2')
        self.assertTrue(all(r[18:]==[0]*9 for r in f));self.assertEqual(m,v.h_mask)
    def test_explicit_Z_label_flip(self):
        ob,ct,_=fixture(deadlines=(19200,19200),z=(2,1));v=safety(MODEL,ob,ct)
        aa=vq_target(ob,ct,v)[0]
        ob=replace(ob,flows=tuple(replace(f,Z=F(1 if j==0 else 2)) for j,f in enumerate(ob.flows)))
        bb=vq_target(ob,ct,safety(MODEL,ob,ct))[0];self.assertNotEqual(aa,bb)
    def test_CE_pushes_teacher_without_G_plus_utility(self):
        logits=torch.tensor([[0.,0.,-torch.inf]],dtype=torch.float64,requires_grad=True)
        ce(logits,torch.tensor([1]),torch.tensor([1.])).backward()
        self.assertGreater(float(logits.grad[0,0]),0);self.assertLess(float(logits.grad[0,1]),0)
    def test_class_B_absent_Y(self):
        ob,ct,_=fixture();v=safety(MODEL,ob,ct);f,_=features(MODEL,ob,ct,v,'B4')
        self.assertTrue(all(r[22]==0 for r in f));self.assertTrue(all(q.Y is None for q in ob.flows))
    def test_pending_time_suppressed(self):
        ob,ct,_=fixture(classes=('A','B'));ob=replace(ob,flows=(replace(ob.flows[0],time_opportunity_safe=False),ob.flows[1]))
        v=safety(MODEL,ob,ct);self.assertFalse(v.time_masks[0])
    def test_stale_rejected(self):
        ob,ct,_=fixture()
        with self.assertRaises(ValueError):safety(MODEL,ob,replace(ct,tick=ct.tick+1))
    def test_shared_initialization(self):
        c=read(CONFIG);a=Learner('B4',7,c);b=Learner('B5',7,c);z=Learner('B6',7,c)
        self.assertEqual(phash(a.policy),phash(b.policy));self.assertEqual(phash(a.policy),phash(z.policy))
    def test_label_free_policy_interface(self):
        from rl_training.stage8c4n_learning import Policy
        self.assertEqual(list(inspect.signature(Policy.forward).parameters),['self','x','present','mask'])
    def test_student_select_no_O(self):
        ob,ct,_=fixture();c=read(CONFIG)
        from .runtime import Scheduler
        class Observer:
            def refresh(self,ctx):return ob
        s=Scheduler(Observer(),MODEL,'B4',Learner('B4',42,c))
        self.assertIsNone(s.calculator);s.select(ct);self.assertEqual(s.online_exact_calls,0)
    def test_core_physics_and_VQ_equality_no_training(self):
        # Independent short synthetic fixture, not a truncated development run.
        c=read(CONFIG);contracts=[dict(flow_id='A0',contract='A'),dict(flow_id='B0',contract='B')]
        packets=[dict(packet_id=f'p{k}',flow_id=cl,ue_id=cl,generation_tick=k*61440,
            deadline_duration_ticks=30720,payload_bytes=20) for k,cl in enumerate(('A0','B0','A0','B0'))]
        s=dict(id='N1-synthetic',contracts=contracts,packets=packets,private_TB_outcomes={p['packet_id']:[False,True] for p in packets},horizon_ticks=8*30720)
        sim,rec,_=run(s,'B0');cc,pp=public_scenario(s)
        old=LeanReportedSimulator(MODEL,cc,s['private_TB_outcomes'],horizon=s['horizon_ticks']);old.add_trace(pp);old.run()
        self.assertEqual(sim.log,old.log);self.assertEqual(sim.observer._flows,old.observer._flows)
        self.assertEqual([r['action'] for r in rec],[r['action'] for r in old.scheduler.audit])
        self.assertTrue(sim.transitions.transitions[-1]['terminal'])
    def test_schedule_never_zero(self):
        c=read(CONFIG);self.assertEqual(c['guide_schedule'],dict(start=1.,end=.2,type='linear over six episodes'))
    def test_teacher_causal_only(self):
        from .runtime import teacher_label
        text=inspect.getsource(teacher_label);self.assertNotIn('outcomes',text);self.assertNotIn('sim.',text)

def main():
    from io import StringIO
    stream=StringIO();res=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DesignTests))
    write('N1_tests.json',dict(tests=res.testsRun,passed=res.wasSuccessful(),failures=len(res.failures),errors=len(res.errors),
        log=stream.getvalue(),policy_optimizer_steps=0,development_training_episodes=0))
    print(stream.getvalue(),flush=True)
    if not res.wasSuccessful():raise SystemExit(2)

if __name__=='__main__':main()
