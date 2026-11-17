import copy
from fractions import Fraction
import unittest

import torch
from r20_6g_tsn.research import kj1_request_opportunity_vq_v2 as N
from r20_6g_tsn.tests.test_kj1_scenario_learning_bridge_v1 import fixture_source
from r20_6g_tsn.tests.test_kj1_scenario_learning_efficiency_v2 import assert_runtime_equal

E,L,M,R = N.E,N.L,N.M,N.R


def sr(ue, epoch=1):
    return dict(ue=ue,kind='SR',epoch_observed=epoch)


def feedback(tick, **fields):
    return dict(ue=11,kind='PUSCH',crc='OK',receive_tick=tick,
                bsr=(),rlc=(),complete_protocols=(),**fields)


class RequestOpportunityTests(unittest.TestCase):
    def debt(self):
        return N.PublicRequestDebt(protocol_bytes=23,deadline_ticks=200,source_end_tick=1000)

    def test_early_request_not_confirmed_bytes_and_original_upper_bound(self):
        debt=self.debt().observe(120,((100,sr(11)),),{11:300})
        entry=debt.entries[11]
        self.assertEqual(entry.debt,Fraction(23*20,200))
        self.assertEqual(entry.octet_mask,0)
        debt.observe(180,((170,sr(11)),),{11:250})
        self.assertEqual(entry.latest_deadline,250)
        debt.observe(230,((220,sr(11)),),{11:400})
        self.assertEqual(entry.latest_deadline,250)
        debt.observe(250,(),{})
        self.assertFalse(entry.active)
        self.assertEqual(debt.normalized(11),0)
        self.assertIn('not_success',entry.closed_reason)
        debt.observe(400,((399,sr(11)),),{11:600})
        self.assertFalse(entry.active)
        self.assertEqual(entry.request_tick,100)

    def test_mixed_UE_SR_is_ambiguous(self):
        debt=self.debt().observe(120,((100,sr(0)),),{0:300})
        self.assertNotIn(0,debt.entries)
        row=feedback(130);row['ue']=0;row['bsr']=({'lcg':1,'lower_bytes':1},)
        debt.observe(140,((130,row),),{0:300})
        self.assertIn(0,debt.entries)

    def test_unique_byte_service_only_and_completion_is_not_CQF(self):
        debt=self.debt().observe(120,((100,sr(11)),),{11:300})
        row=feedback(140);row['rlc']=({'lcid':4,'offset':0,'data_octets':1},)
        debt.observe(150,((140,row),),{11:300})
        before=debt.entries[11].debt
        debt.observe(150,((140,row),),{11:300})
        self.assertEqual(debt.entries[11].debt,before)
        zero=feedback(155);zero['bsr']=({'lcg':1,'lower_bytes':0},)
        debt.observe(160,((155,zero),),{11:300})
        self.assertTrue(debt.entries[11].active)
        done=feedback(170);done['complete_protocols']=((4,0),)
        debt.observe(180,((170,done),),{11:300})
        self.assertFalse(debt.entries[11].active)
        self.assertIn('not_CQF_success',debt.entries[11].closed_reason)

    def test_causal_channel_validation(self):
        for records in (((120,sr(11)),),((100,dict(sr(11),private_deadline=300)),),
                        ((100,dict(sr(11),receive_tick=99)),)):
            with self.assertRaises(ValueError):self.debt().observe(120,records,{11:300})
        with self.assertRaises(ValueError):self.debt().observe(120,((100,sr(11)),),{})

    def test_early_actual_SR_opportunity_common_features_and_physical_order(self):
        source=(M.C.SourceMessage(11,'E2',R.MS,'fixture',bytes(range(20))),)
        episode=N.LearningEpisode(source,phase=0,horizon=5*R.MS,scope='technical_subset')
        tick=R.span(1,0,8)[0]
        episode.runtime.advance(tick)
        episode.public.observe(tick,episode.port.drain())
        self.assertNotIn(11,episode.public.debt.entries)
        self.assertGreater(episode.public.request_debt.normalized(11),0)
        ao,a,_,_=E.build_menu(copy.deepcopy(episode.public),use_vq=False)
        bo,b,_,_=N.build_menu(copy.deepcopy(episode.public),use_vq=False)
        co,c,_,_=N.build_menu(copy.deepcopy(episode.public),use_vq=True)
        self.assertEqual(tuple(ao),tuple(bo));self.assertEqual(tuple(bo),tuple(co))
        self.assertEqual(L.pack(a),L.pack(b))
        fa=a.features[torch.tensor(a.inverse,dtype=torch.int64)]
        fc=c.features[torch.tensor(c.inverse,dtype=torch.int64)]
        self.assertTrue(torch.equal(fa[:,:21],fc[:,:21]))
        self.assertGreater(float(fc[:,21].max()),0)
        self.assertFalse(bool(fc[:,22:].any()))
        self.assertFalse(bool(fc[fc[:,11]<=0,21].any()))
        ref=L.NumericMenu(N.public_features(episode.public,tuple(co),use_vq=True))
        self.assertEqual(L.pack(c),L.pack(ref))
        # The numerical policy input remains detached from private source/world.
        menu_before=L.pack(c)
        episode.runtime._messages.clear()
        self.assertEqual(menu_before,L.pack(N.build_menu(episode.public,use_vq=True)[1]))

    def test_two_phase_noVQ_complete_state_replay_update_and_restore_equivalence(self):
        for phase in (0,1920):
            old=E.ScenarioPPO(use_vq=False,seed=0,max_buffer_bytes=32*1024**2,allow_updates=True)
            new=N.ScenarioPPO(use_vq=False,seed=0,max_buffer_bytes=32*1024**2,allow_updates=True)
            kwargs=dict(phase=phase,scope='technical_subset',horizon=6*R.MS,collect=True,deterministic=False)
            a=E.LearningEpisode(fixture_source(),learner=old,**kwargs)
            b=N.LearningEpisode(fixture_source(),learner=new,**kwargs)
            for _ in range(7):a.step();b.step()
            b=N.LearningEpisode.restore_bytes(b.checkpoint_bytes());new=b.learner
            while not a.complete:a.step();b.step()
            assert_runtime_equal(a.runtime,b.runtime)
            self.assertEqual(a.grant_log,b.grant_log);self.assertEqual(a.journal,b.journal)
            self.assertEqual(a.public.debt.snapshot(),b.public.debt.snapshot())
            self.assertEqual(old.buffer,new.buffer)
            self.assertTrue(torch.equal(old.generator.get_state(),new.generator.get_state()))
            old.update();new.update()
            self.assertEqual(old.parameter_digest(),new.parameter_digest())
            self.assertEqual(old.updates,new.updates)
            with self.assertRaises(ValueError):N.LearningEpisode.restore_bytes(a.checkpoint_bytes())

    def test_PPO_update_and_world_step_are_inherited(self):
        self.assertIs(N.ScenarioPPO.update,E.ScenarioPPO.update)
        self.assertIs(N.LearningEpisode.step,E.LearningEpisode.step)
        self.assertIs(N.LearningEpisode.settle,E.LearningEpisode.settle)


if __name__=='__main__':unittest.main()
