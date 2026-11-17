import copy
import ast
import importlib
from pathlib import Path
from dataclasses import replace
import random
import unittest
import torch
from r20_6g_tsn.research import kj1_scenario_learning_efficiency_v1 as E
from r20_6g_tsn.tests.test_kj1_scenario_learning_bridge_v1 import public_fixture,fixture_source,learner
L,M,R=E.L,E.M,E.R


def equal_menus(test,p,use_vq):
    ao,am,ast,asc=L.build_menu(p,use_vq=use_vq)
    bo,bm,bst,bsc=E.build_menu(p,use_vq=use_vq)
    test.assertEqual((ao,ast,asc),(tuple(bo),bst,bsc))
    for i in (0,len(bo)//2,len(bo)-1):test.assertEqual(ao[i],bo[i])
    test.assertEqual(ao,E.physical_options(p)[0])
    for field in ('feature_bytes','counts','inverse','members','size'):
        test.assertEqual(getattr(am,field),getattr(bm,field),field)
    test.assertTrue(torch.equal(am.features,bm.features))
    test.assertTrue(torch.equal(am.multiplicities,bm.multiplicities))
    test.assertEqual(L.pack(am),L.pack(bm))
    return ao,am,bm


class EfficiencyTests(unittest.TestCase):
    def test_recovery_keeps_numeric_budget_job_and_watchdog_logic(self):
        root=Path(__file__).resolve().parents[2]
        base=root/'r20_6g_tsn/artifacts/kj1_scenario_learning_readiness_v1_20261103'
        new=root/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v1_20261103'
        for filename,names in [('diagnostic.py',('BudgetGuard','first_cost_gate','conclude','job_table')),
                               ('supervise.py',('memory','supervise','main'))]:
            parsed=[]
            for folder in (base,new):
                parsed.append({n.name:ast.dump(n,include_attributes=False) for n in ast.parse((folder/filename).read_text(encoding='utf-8')).body if hasattr(n,'name')})
            for name in names:self.assertEqual(parsed[0][name],parsed[1][name])
        d=importlib.import_module('r20_6g_tsn.artifacts.kj1_scenario_learning_efficiency_v1_20261103.diagnostic')
        kwargs=dict(phase=0,scope='technical_subset',horizon=6*R.MS,collect=True,deterministic=False)
        a=L.LearningEpisode(fixture_source(),learner=learner(False),**kwargs)
        b=E.LearningEpisode(fixture_source(),learner=learner(False),**kwargs)
        for _ in range(7):a.step();b.step()
        self.assertTrue(d.compare_legacy_prefix(b,a)['passed'])
        b.learner.guard=d.BudgetGuard(dict(total_wall_seconds=7200,closeout_reserve_seconds=120,
            rss_bytes=2*1024**3,committed_bytes=4*1024**3))
        restored=E.LearningEpisode.restore_bytes(b.checkpoint_bytes())
        self.assertEqual(restored.learner.guard.start,b.learner.guard.start)

    def test_both_arms_codec_distribution_and_rng_match(self):
        for vq in (False,True):
            _,old,new=equal_menus(self,public_fixture(),vq)
            a,b=learner(vq),learner(vq)
            for _ in range(8):
                self.assertEqual(a.select_menu(old),b.select_menu(new))
            self.assertEqual(a.select_menu(old,deterministic=True),b.select_menu(new,deterministic=True))
            self.assertTrue(torch.equal(a.generator.get_state(),b.generator.get_state()))

    def test_no_cross_commit_cache_and_original_ledger_acceptance(self):
        p=public_fixture()
        for _ in range(4):
            options,_,_=equal_menus(self,p,True)
            if options[0] is None:break
            self.assertTrue(p.legal_reference(options[0]));p.commit(options[0])

    def test_urgent_empty_and_exhausted_control_cases(self):
        p=public_fixture();p.ues[10].request_times=(p.tick-1,)*3
        equal_menus(self,p,True)
        p=public_fixture();p.ledger.controls[2,'middle']=8
        self.assertEqual(equal_menus(self,p,True)[0],(None,))
        p=public_fixture()
        for u in p.ues.values():u.request_times=();u.positive_bsr=False
        self.assertEqual(equal_menus(self,p,False)[0],(None,))

    def test_pid_reuse_assembly_prior_dci_and_slot_capacity_edges(self):
        for case in range(8):
            p=public_fixture()
            rows=p.rows();g=p.grant(10,rows[-1])
            if case==0:
                for pid in range(1,16):p.last_pid[10,pid]=(p.tick,0)
            elif case==1:p.ledger.last_pid_end[10,1]=p.tick+1
            elif case==2:p.ledger.last_dci_pusch[10]=(p.tick-1,g.interval[0]+1)
            elif case==3:p.ledger.last_dci_pusch[10]=(g.control[1],g.interval[0]+1)
            elif case==4:p.last_pid[10,1]=(p.tick-R.DECODE-1,1)
            elif case==5:
                p.law=M.C.TimingLaw(delays=dict(p.law.delays),assembly_lead_ticks=R.MS//4,
                    evidence_kind='technical_fixture',reference='legal boundary fixture')
            elif case==6:
                p.ledger.grants.append(g)
                p.ledger.capability=replace(p.ledger.capability,different_tb_per_slot=1)
            else:p.ledger.grants.append(replace(g,dci_epoch=g.dci_epoch+1))
            equal_menus(self,p,True)

    def test_fixed_randomized_public_resource_histories(self):
        rng=random.Random(20261103)
        for _ in range(30):
            p=public_fixture();rows=p.rows()
            for ue in (0,1,2,3,14,20):
                p.ues[ue]=copy.deepcopy(p.ues[10])
            p._candidate_ues=set(p.ues)
            for _ in range(rng.randrange(5)):
                g=p.grant(rng.choice(tuple(p.ues)),rng.choice(rows))
                if rng.random()<.5:g=replace(g,pid=2)
                p.ledger.grants.append(g)
            for ue in p.ues:
                if rng.random()<.3:p.last_pid[ue,1]=(p.tick-R.DECODE+rng.choice((-1,0,1)),rng.randrange(2))
                if rng.random()<.3:p.ledger.last_dci_pusch[ue]=(p.tick-rng.randrange(4),p.tick+R.MS)
            equal_menus(self,p,bool(rng.randrange(2)))

    def test_full_technical_episode_and_checkpoint_match(self):
        for phase in (0,1920):
            for vq in (False,True):
                a,b=learner(vq),learner(vq)
                kwargs=dict(phase=phase,scope='technical_subset',horizon=6*R.MS,
                    role='TECHNICAL',collect=True,deterministic=False)
                old=L.LearningEpisode(fixture_source(),learner=a,**kwargs)
                new=E.LearningEpisode(fixture_source(),learner=b,**kwargs)
                for _ in range(7):old.step();new.step()
                new=E.LearningEpisode.restore_bytes(new.checkpoint_bytes())
                while not old.complete:old.step();new.step()
                self.assertEqual(old.grant_log,new.grant_log)
                self.assertEqual(old.journal,new.journal)
                self.assertEqual(old.public.debt.snapshot(),new.public.debt.snapshot())
                self.assertEqual(L.learner_digest(old.learner),L.learner_digest(new.learner))


if __name__=='__main__':unittest.main()
