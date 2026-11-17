import ast
from collections import deque,defaultdict
import copy
import inspect
import importlib
from pathlib import Path
import pickle
import random
import textwrap
import unittest
import torch
from r20_6g_tsn.research import kj1_scenario_learning_efficiency_v2 as N
from r20_6g_tsn.tests.test_kj1_scenario_learning_bridge_v1 import public_fixture,fixture_source,learner
E,L,M,R=N.E,N.L,N.M,N.R


def runtime_bytes(runtime):
    r=pickle.loads(pickle.dumps(runtime,protocol=5))
    if isinstance(r,N.IndexedScenarioRuntime):
        del r._sr_occasion_ues
        r.__class__=M.S.ScenarioRuntime
    return pickle.dumps(r,protocol=5)


def assert_runtime_equal(a,b):
    """Compare every original state value; ignore the new derived index only.

    Pickle byte streams additionally encode tuple/string aliasing, which can
    differ after a save/restore without any value difference. Check the actual
    cyclic object graph, including UE owners, instead of that representation.
    """
    seen=set()
    def compare(x,y,path):
        if (id(x),id(y)) in seen:return
        seen.add((id(x),id(y)))
        if path=='runtime':
            dx=dict(vars(x));dy=dict(vars(y));dx.pop('_sr_occasion_ues',None);dy.pop('_sr_occasion_ues',None)
            return compare(dx,dy,path+'.state')
        assert type(x) is type(y),(path,type(x),type(y))
        if isinstance(x,dict):
            assert x.keys()==y.keys(),(path,'keys')
            if isinstance(x,defaultdict):assert x.default_factory==y.default_factory,path
            for k in x:compare(x[k],y[k],path+'.'+str(k))
        elif isinstance(x,(list,tuple,deque)):
            assert len(x)==len(y),(path,'length')
            if isinstance(x,deque):assert x.maxlen==y.maxlen,path
            for i,(u,v) in enumerate(zip(x,y)):compare(u,v,path+f'[{i}]')
        elif hasattr(x,'__dict__'):compare(vars(x),vars(y),path+'.fields')
        else:assert x==y,(path,x,y)
    compare(a,b,'runtime')


def equal_menus(p,vq):
    a=copy.deepcopy(p);b=copy.deepcopy(p)
    ao,am,at,asc=E.build_menu(a,use_vq=vq)
    bo,bm,bt,bsc=N.build_menu(b,use_vq=vq)
    assert (tuple(ao),at,asc)==(tuple(bo),bt,bsc)
    for f in ('feature_bytes','counts','members','inverse','size'):assert getattr(am,f)==getattr(bm,f),f
    assert torch.equal(am.features,bm.features)
    assert L.pack(am)==L.pack(bm)
    assert a._forecast_cache==b._forecast_cache
    assert a.candidates()==b.candidates()
    return am,bm


class EfficiencyV2Tests(unittest.TestCase):
    def test_unchanged_budget_guards_job_order_and_decision_criteria(self):
        root=Path(__file__).resolve().parents[2]
        base=root/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v1_20261103'
        new=root/'r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v2_20261103'
        for filename,names in [('diagnostic.py',('BudgetGuard','first_cost_gate','conclude','job_table','compare_legacy_prefix')),
                               ('supervise.py',('memory','supervise','main'))]:
            parsed=[]
            for folder in (base,new):
                parsed.append({n.name:ast.dump(n,include_attributes=False) for n in ast.parse((folder/filename).read_text(encoding='utf-8')).body if hasattr(n,'name')})
            for name in names:self.assertEqual(parsed[0][name],parsed[1][name])
        d=importlib.import_module('r20_6g_tsn.artifacts.kj1_scenario_learning_efficiency_v2_20261103.diagnostic')
        kwargs=dict(phase=0,scope='technical_subset',horizon=6*R.MS,collect=True,deterministic=False)
        a=E.LearningEpisode(fixture_source(),learner=learner(False),**kwargs)
        b=N.LearningEpisode(fixture_source(),learner=learner(False),**kwargs)
        for _ in range(7):a.step();b.step()
        self.assertTrue(d.compare_legacy_prefix(b,a)['passed'])
        b.learner.guard=d.BudgetGuard(dict(total_wall_seconds=7200,closeout_reserve_seconds=120,
            rss_bytes=2*1024**3,committed_bytes=4*1024**3))
        c=N.LearningEpisode.restore_bytes(b.checkpoint_bytes())
        self.assertEqual(c.learner.guard.start,b.learner.guard.start)
        assert_runtime_equal(b.runtime,c.runtime)

    def test_event_loop_diff_is_only_ordered_SR_membership(self):
        old=ast.parse(textwrap.dedent(inspect.getsource(N.V1.ExplicitTimingRuntime.advance)))
        new=ast.parse(textwrap.dedent(inspect.getsource(N.IndexedScenarioRuntime._advance_indexed)))
        target=lambda tree:[n for n in ast.walk(tree) if isinstance(n,ast.For) and ast.unparse(n.target)=='(ue, local)'][0]
        a,b=target(old),target(new)
        b.iter=copy.deepcopy(a.iter);b.body=copy.deepcopy(a.body[:3])+b.body
        # Original filter consists of parity-if, cell assignment, cell-if.
        new.body[0].name='advance'
        self.assertEqual(ast.dump(old,include_attributes=False),ast.dump(new,include_attributes=False))

    def test_full_menus_both_arms_and_mutation_boundaries(self):
        for vq in (False,True):
            p=public_fixture()
            for _ in range(4):
                a,b=equal_menus(p,vq)
                x,y=learner(vq),learner(vq)
                for _ in range(5):self.assertEqual(x.select_menu(a),y.select_menu(b))
                self.assertTrue(torch.equal(x.generator.get_state(),y.generator.get_state()))
                options=N.physical_options(p)[0]
                if options[0] is None:break
                p.commit(options[0])

    def test_feature_law_debt_periodic_support_and_empty_boundaries(self):
        rng=random.Random(20261103)
        for index in range(24):
            p=public_fixture()
            p.ues[0]=copy.deepcopy(p.ues[10]);p._candidate_ues=set(p.ues)
            for ue,u in p.ues.items():
                u.lo=rng.randrange(0,2);u.hi=rng.randrange(2,4)
                u.completed=bool(rng.randrange(2))
                if index%4==0:u.request_times=();u.positive_bsr=False
            if index%4==1:p.ues[10].request_times=(p.tick-1,)*3
            if index%4==2:p.ledger.controls[2,'middle']=8
            if index%4==3:
                p.law=M.C.TimingLaw(delays={c:R.MS//8 for c in M.C.CLASSES},assembly_lead_ticks=R.MS//4,
                    evidence_kind='technical_fixture',reference='equivalent nonzero timing test')
            equal_menus(p,bool(index%2))

    def test_two_phases_both_arms_full_technical_and_restore(self):
        for phase in (0,1920):
            for vq in (False,True):
                kwargs=dict(phase=phase,scope='technical_subset',horizon=6*R.MS,collect=True,deterministic=False)
                a=E.LearningEpisode(fixture_source(),learner=learner(vq),**kwargs)
                b=N.LearningEpisode(fixture_source(),learner=learner(vq),**kwargs)
                for _ in range(7):a.step();b.step()
                assert_runtime_equal(a.runtime,b.runtime)
                b=N.LearningEpisode.restore_bytes(b.checkpoint_bytes())
                while not a.complete:a.step();b.step()
                assert_runtime_equal(a.runtime,b.runtime)
                self.assertEqual(a.grant_log,b.grant_log);self.assertEqual(a.journal,b.journal)
                self.assertEqual(a.public.debt.snapshot(),b.public.debt.snapshot())
                self.assertEqual(L.learner_digest(a.learner),L.learner_digest(b.learner))

    def test_SR_index_preserves_insertion_order_all_cells_and_callbacks(self):
        ids=list(range(10,9999,71));random.Random(811).shuffle(ids)
        sources=tuple(M.C.SourceMessage(u,'E2',(i%2)*R.MS,f'fixture:{u}',bytes(range(20))) for i,u in enumerate(ids))
        kwargs=dict(phase=0,scope='technical_subset',horizon=6*R.MS)
        a=E.LearningEpisode(sources,**kwargs);b=N.LearningEpisode(sources,**kwargs)
        for tick in sorted({0,1,R.MS,2*R.MS,3*R.MS,6*R.MS}):
            a.runtime.advance(tick);b.runtime.advance(tick)
            self.assertEqual(runtime_bytes(a.runtime),runtime_bytes(b.runtime))
            for key,items in b.runtime._sr_occasion_ues.items():
                expected=[(u,v) for u,v in b.runtime._ues.items() if (u%2,)+b.runtime._sr_cells[(u//2)//12][:2]==key]
                self.assertEqual(items,expected)
                self.assertTrue(all(local.owner is b.runtime for _,local in items))

    def test_rejected_time_and_fault_latching_match(self):
        for invalid in (-1,7*R.MS,True):
            kwargs=dict(phase=0,scope='technical_subset',horizon=6*R.MS)
            a=E.LearningEpisode((),**kwargs).runtime;b=N.LearningEpisode((),**kwargs).runtime
            for r in (a,b):
                with self.assertRaises(ValueError):r.advance(invalid)
            self.assertEqual(runtime_bytes(a),runtime_bytes(b))
        for r in (a,b):
            r._push(1,0,'unmodelled_test_event',None)
            with self.assertRaises(RuntimeError):r.advance(1)
        self.assertEqual(a._fault,b._fault)
        self.assertEqual(runtime_bytes(a),runtime_bytes(b))


if __name__=='__main__':unittest.main()
