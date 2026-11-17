import copy
from dataclasses import replace
import pickle
from pathlib import Path
import importlib.util
import subprocess
import sys
import time
import unittest

import torch

from r20_6g_tsn.research import kj1_scenario_learning_bridge_v1 as L

M, R = L.M, L.R


def fixture_source():
    return tuple(M.C.SourceMessage(u,c,g*R.MS,c,bytes(range(20)))
        for u,c,g in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(10,'E2',1)))


def public_fixture():
    law,ep = M.binding(scope='technical_subset')
    p = M.PublicState(law,ep,6*R.MS)
    p.tick = R.span(2,0,8)[0]
    for u in (10,12):
        state = p.ue(u)
        state.lo,state.hi,state.first_sr = 1,2,2*R.MS-100
        state.request_times = (2*R.MS-200,)
    positive = dict(kind='PUSCH',ue=10,crc='OK',grant_id='technical',pid=1,
        receive_tick=2*R.MS-1,bsr=({'lcg':1,'lower_bytes':1},),
        rlc=({'lcid':4,'si':1,'offset':0,'data_octets':1},),complete_protocols=())
    p.debt.observe(2*R.MS,((2*R.MS-1,positive),))
    p.debt.observe(p.tick,())
    return p


def learner(use_vq=True, updates=False):
    return L.ScenarioPPO(use_vq=use_vq,seed=0,max_buffer_bytes=32*1024*1024,allow_updates=updates)


def synthetic_update(agent):
    menu = L.NumericMenu(((0.,)*24,(.1,)*24))
    for _ in range(4):
        agent.select_menu(menu,record=True)
    agent.buffer[1]['reward'] = .2
    agent.buffer[-1].update(reward=.1,terminated=True)
    return agent.update()


def driver():
    path=Path(__file__).resolve().parents[1]/'artifacts/kj1_scenario_learning_readiness_v1_20261103/diagnostic.py'
    spec=importlib.util.spec_from_file_location('technical_prepared_driver',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class LearningBridgeTests(unittest.TestCase):
    def test_complete_common_menu_and_arm_permissions(self):
        p = public_fixture()
        options,a,stamp,scope = L.build_menu(p,use_vq=False)
        other,b,stamp2,_ = L.build_menu(p,use_vq=True)
        expected = tuple(g for u in p.candidates() for row in p.rows()
            for g in (p.grant(u,row),) if p.legal_reference(g))+(None,)
        self.assertEqual(options,expected)
        self.assertEqual(options,other)
        self.assertEqual(stamp,stamp2)
        self.assertTrue(any(g and g.width==2 for g in options))
        self.assertTrue(any(g and g.width==12 for g in options))
        fa=a.features[torch.tensor(a.inverse,dtype=torch.int64)]
        fb=b.features[torch.tensor(b.inverse,dtype=torch.int64)]
        self.assertTrue(torch.equal(fa[:,:21],fb[:,:21]))
        self.assertEqual(float(fa[:,21:].abs().sum()),0.)
        self.assertGreater(float(fb[:,21:].abs().sum()),0.)

    def test_public_vq_can_affect_logits_not_just_be_saved(self):
        p=public_fixture();agent=learner()
        with torch.no_grad():
            for param in agent.model.actor.parameters(): param.zero_()
            agent.model.actor[0].weight[0,21]=1
            agent.model.actor[2].weight[0,0]=1
            agent.model.actor[4].weight[0,0]=1
        _,on,_,_=L.build_menu(p,use_vq=True)
        _,off,_,_=L.build_menu(p,use_vq=False)
        a=L.CountedDistribution(agent.model,on.features,on.multiplicities)
        b=L.CountedDistribution(agent.model,off.features,off.multiplicities)
        self.assertGreater(float((a.logits.max()-a.logits.min()).detach()),0.)
        self.assertEqual(float((b.logits.max()-b.logits.min()).detach()),0.)

    def test_equivalent_feature_reuse_is_bitwise_and_VQ_has_gradient(self):
        p=public_fixture();options,_=L.physical_options(p)
        for arm in (False,True):
            fast=L.public_features(p,options,use_vq=arm)
            original=L.public_features(p,options,use_vq=arm,reuse_equivalent_features=False)
            self.assertEqual(L.NumericMenu(fast).feature_bytes,L.NumericMenu(original).feature_bytes)
            agent=learner(arm);menu=L.NumericMenu(fast)
            dist=L.CountedDistribution(agent.model,menu.features,menu.multiplicities)
            index=next(i for i,g in enumerate(options) if g and g.ue==10 and g.width==12)
            (-dist.log_prob(index,menu.inverse)).backward()
            gradient=float(agent.model.actor[0].weight.grad[:,21:].abs().sum())
            self.assertGreater(gradient,0.) if arm else self.assertEqual(gradient,0.)

    def test_actual_SR_small_report_debt_and_timely_full_service(self):
        # Odd UE's source at1ms can report SR that epoch. No blind probing.
        source=(M.C.SourceMessage(11,'E2',R.MS,'technical_debt',bytes(range(20))),)
        e=L.LearningEpisode(source,phase=0,horizon=5*R.MS,scope='technical_subset')
        def observe(tick):
            e.runtime.advance(tick);e.public.observe(tick,e.port.drain());e.settle()
        observe(R.span(1,0,8)[0])
        self.assertIn(11,e.public.candidates())
        small=next(g for g in L.physical_options(e.public)[0]
                   if g and g.ue==11 and g.width==2 and g.epoch==1 and g.slot==1)
        e.port.submit(small);e.public.commit(small)
        observe(2*R.MS)
        self.assertIn(11,e.public.debt.entries)
        observe(R.span(2,0,8)[0])
        self.assertGreater(e.public.debt.entries[11].debt,0.)
        full=M.CausalPolicy('DEADLINE').choose(e.public)
        self.assertIsNotNone(full);self.assertEqual(full.width,12)
        self.assertGreater(e.public.score(full),0.)
        row=L.public_features(e.public,(full,),use_vq=True)[0]
        self.assertGreater(row[21],0.);self.assertGreater(row[23],0.)
        e.port.submit(full);e.public.commit(full)
        observe(5*R.MS)
        self.assertEqual(e.journal['technical_debt'][1],True)
        self.assertEqual(e.runtime._messages['technical_debt'].deadline_tick,3*R.MS)

    def test_debt_closes_on_protocol_not_zero_BSR_and_no_private_endpoint(self):
        p=public_fixture();entry=p.debt.entries[10]
        self.assertTrue(entry.active);self.assertGreater(entry.debt,0)
        tick=p.tick+100
        base=dict(kind='PUSCH',ue=10,crc='OK',grant_id='fixture',pid=1,receive_tick=tick-1,rlc=())
        p.debt.observe(tick,((tick-1,dict(base,bsr=({'lcg':1,'lower_bytes':0},),complete_protocols=())),))
        self.assertTrue(entry.active)
        base['receive_tick']=tick
        p.debt.observe(tick+1,((tick,dict(base,bsr=(),complete_protocols=((4,0),))),))
        self.assertFalse(entry.active)
        self.assertIn('not_CQF_success',entry.closed_reason)

    def test_urgent_maintenance_matches_rule_and_is_not_a_learned_permission(self):
        p=public_fixture();u=p.ues[10]
        u.request_times=(p.tick-1,)*(p.profile['mac_and_bearer']['sr_trans_max']-1)
        options,scope=L.physical_options(p)
        self.assertEqual(options,(M.CausalPolicy('DEADLINE').choose(p),))
        self.assertIn('maintenance',scope)

    def test_availability_feature_uses_law_not_N2(self):
        p=public_fixture();p.ues[10].lo=p.ues[10].hi=2
        g=next(g for g in L.physical_options(p)[0] if g and g.ue==10 and g.width==12)
        row=L.public_features(p,(g,),use_vq=True)[0]
        self.assertEqual(row[10],1.)
        delayed=copy.deepcopy(p)
        delayed.law=M.C.TimingLaw(delays={c:R.MS for c in M.C.CLASSES},assembly_lead_ticks=0,
            evidence_kind='conditional_analysis',reference='technical availability perturbation')
        g=replace(g,epoch=2,slot=1,symbol=4)
        self.assertEqual(L.public_features(delayed,(g,),use_vq=True)[0][10],0.)

    def test_detached_actor_inputs_and_private_source_noninterference(self):
        menus=[]
        for birth in (1,2):
            source=(M.C.SourceMessage(10,'E2',birth*R.MS,'private',bytes(range(20))),)
            e=L.LearningEpisode(source,phase=0,scope='technical_subset',horizon=6*R.MS)
            menus.append(L.build_menu(e.public,use_vq=True)[1])
        self.assertEqual(menus[0].feature_bytes,menus[1].feature_bytes)
        self.assertFalse(any(k in vars(menus[0]) for k in ('runtime','source','owner','public','reward')))
        p=public_fixture();_,m,_,_=L.build_menu(p,use_vq=True)
        before=m.features.clone();p.ues[10].hi=1;p.debt.entries[10].debt*=2
        self.assertTrue(torch.equal(before,m.features))

    def test_counted_distribution_and_replay_equal_expanded_physical_actions(self):
        agent=learner();p=public_fixture()
        options,menu,_,_=L.build_menu(p,use_vq=True)
        dist=L.CountedDistribution(agent.model,menu.features,menu.multiplicities)
        expanded=menu.features[torch.tensor(menu.inverse,dtype=torch.int64)]
        reference,value=agent.model(expanded,torch.ones(menu.size,dtype=torch.bool))
        self.assertAlmostEqual(float(dist.value.detach()),float(value.detach()),places=6)
        for i in (0,menu.size//2,menu.size-1):
            self.assertAlmostEqual(float(dist.log_prob(i,menu.inverse).detach()),float(reference.log_prob(torch.tensor(i)).detach()),places=6)
        f,c,inv=L.unpack(L.pack(menu))
        self.assertTrue(torch.equal(f,menu.features));self.assertEqual(list(inv),list(menu.inverse))
        self.assertEqual(list(c),list(menu.multiplicities))
        self.assertAlmostEqual(float(dist.group_probs.sum().detach()),1.,places=12)

    def test_actual_small_full_admission_agrees(self):
        p=public_fixture()
        for width in (2,12):
            g=next(g for g in L.physical_options(p)[0] if g and g.width==width)
            law,ep=M.binding(scope='technical_subset')
            runtime=M.S.ScenarioRuntime(endpoints=ep,law=law,horizon_end_tick=6*R.MS,
                gateway_policy='causal_fifo',mode='IDEAL_STRUCTURE')
            runtime.register_sources(());runtime.advance(p.tick)
            M.S.ControllerPort(runtime).submit(g)
            self.assertEqual(runtime.ledger.grants[-1],g)

    def test_new_step_loop_matches_frozen_rule_world(self):
        for phase in (0,1920):
            a=M.CommonEpisode(fixture_source(),phase=phase,policy='DEADLINE',horizon=6*R.MS,scope='technical_subset')
            b=L.LearningEpisode(fixture_source(),phase=phase,horizon=6*R.MS,scope='technical_subset')
            while not a.complete: a.step()
            while not b.complete: b.step()
            self.assertEqual(a.grant_log,b.grant_log)
            self.assertEqual(a.runtime._public,b.runtime._public)
            self.assertEqual(a.journal,b.journal)
            self.assertEqual(a.public.debt.snapshot(),b.public.debt.snapshot())

    def test_reward_paid_at_actual_finish_to_preceding_action(self):
        agent=learner()
        e=L.LearningEpisode(fixture_source(),phase=0,learner=agent,collect=True,
            horizon=6*R.MS,scope='technical_subset')
        menu=L.NumericMenu(((0.,)*24,(.1,)*24))
        agent.select_menu(menu,record=True)
        e.runtime.advance(R.span(0,1,2)[1]+R.DECODE+R.FORWARD)
        e.settle();self.assertEqual(sum(r['reward'] for r in agent.buffer),0.)
        # Arrival is not service admission: cross the next collection boundary
        # to obtain a scheduled (still future) cycle-end completion.
        e.runtime.advance((e.runtime.tick//M.S.CYCLE+1)*M.S.CYCLE)
        e.settle();self.assertEqual(sum(r['reward'] for r in agent.buffer),0.)
        finish=min(e.runtime._cqf._finishes.values())
        e.runtime.advance(finish-1);e.settle();self.assertEqual(agent.buffer[0]['reward'],0.)
        e.runtime.advance(finish);e.settle();paid=agent.buffer[0]['reward']
        self.assertGreater(paid,0)
        agent.select_menu(menu,record=True)
        e.settle();self.assertEqual(agent.buffer[0]['reward'],paid)
        self.assertEqual(agent.buffer[1]['reward'],0.)

    def test_checkpoint_continuation_includes_optimizer_rng_replay_and_rewards(self):
        agent=learner(updates=True);synthetic_update(agent)
        e=L.LearningEpisode(fixture_source(),phase=1920,learner=agent,collect=True,deterministic=False,
            horizon=6*R.MS,scope='technical_subset')
        for _ in range(7): e.step()
        restored=L.LearningEpisode.restore_bytes(e.checkpoint_bytes())
        self.assertEqual(L.learner_digest(e.learner),L.learner_digest(restored.learner))
        for episode in (e,restored):
            while not episode.complete: episode.step()
        self.assertEqual(e.grant_log,restored.grant_log)
        self.assertEqual(e.journal,restored.journal)
        self.assertEqual(e.public.debt.snapshot(),restored.public.debt.snapshot())
        self.assertEqual(L.learner_digest(e.learner),L.learner_digest(restored.learner))
        self.assertEqual(e.paid_count,e.uncontrolled_prefix_count+e.decision_reward_count)
        self.assertTrue(e.learner.buffer[-1]['terminated'])
        e.learner.update();restored.learner.update()
        self.assertEqual(L.learner_digest(e.learner),L.learner_digest(restored.learner))

    def test_paired_initialization_and_frozen_evaluation_guards(self):
        a,b=learner(False),learner(True)
        self.assertEqual(a.parameter_digest(),b.parameter_digest())
        self.assertTrue(torch.equal(a.generator.get_state(),b.generator.get_state()))
        a.freeze();before=L.learner_digest(a)
        e=L.LearningEpisode(fixture_source(),phase=0,learner=a,role='TECHNICAL',
            horizon=6*R.MS,scope='technical_subset')
        while not e.complete:e.step()
        self.assertEqual(before,L.learner_digest(a))
        with self.assertRaises(ValueError):a.update()
        with self.assertRaises(ValueError):L.ModelPolicy(a,collect=True,deterministic=True)
        with self.assertRaises(ValueError):L.LearningEpisode(fixture_source(),phase=0,learner=b,role='EVAL')

    def test_replay_budget_is_stop_not_trimming_and_old_schema_rejected(self):
        a=learner();a.max_buffer_bytes=1
        with self.assertRaises(Exception):a.select_menu(L.NumericMenu(((0.,)*24,(.1,)*24)),record=True)
        self.assertFalse(a.buffer)
        a.feature_names=('old',)*24
        with self.assertRaises(ValueError):a.select_menu(L.NumericMenu(((0.,)*24,)))
        with self.assertRaises(ValueError):L.LearningEpisode.restore_bytes(pickle.dumps(dict(format='OLD',feature_schema=())))

    def test_data_roles_are_registered_and_disjoint_without_sampling(self):
        roles={L.source_namespace(r,i) for r,i in [('TRAIN',0),('TRAIN',1),('EVAL',0)]}
        self.assertEqual(len(roles),3)
        self.assertTrue(all('COMMON_E1' not in n for n in roles))
        with self.assertRaises(ValueError):L.source_namespace('EVAL',1)

    def test_prepared_job_order_holds_eval_until_all_training_finishes(self):
        d=driver();jobs=d.job_table(dict(train_episode_order_per_arm=[[0,0],[0,1920],[1,0],[1,1920]],phases=[0,1920]))
        self.assertEqual(len(jobs),14)
        self.assertTrue(all(j['role']=='TRAIN' for j in jobs[:8]))
        self.assertTrue(all(j['role']=='EVAL' for j in jobs[8:]))
        self.assertEqual([j['arm'] for j in jobs[8:]],['DEADLINE']*2+['noVQ']*2+['VQ']*2)

    def test_prepared_cost_gate_and_guard_stop_without_any_model_update(self):
        d=driver();p=dict(cost_evidence={'update_seconds_per_record_epoch':.002},
            learning={'update_epochs':4},preparation_charged_seconds=100,
            budget={'closeout_reserve_seconds':120,'total_wall_seconds':7200})
        self.assertTrue(d.first_cost_gate(p,collection_seconds=30,learned_decisions=1000,
            checkpoint_seconds=.3,already_charged=150)['passed'])
        self.assertFalse(d.first_cost_gate(p,collection_seconds=1000,learned_decisions=1000,
            checkpoint_seconds=.3,already_charged=1100)['passed'])
        self.assertFalse(d.first_cost_gate(p,collection_seconds=1,learned_decisions=0,
            checkpoint_seconds=.1,already_charged=101)['passed'])
        guard=d.BudgetGuard({'total_wall_seconds':1,'closeout_reserve_seconds':0},start=time.perf_counter()-2)
        with self.assertRaises(d.ScopeStop):guard()

    def test_prepared_decision_does_not_upgrade_partial_or_one_phase_gain(self):
        d=driver();p=dict(phases=[0,1920]);results=[dict(role='TRAIN') for _ in range(8)]
        for arm in ('DEADLINE','noVQ','VQ'):
            for phase in p['phases']:
                timely=1600+(int(arm=='VQ' and phase==1920))
                classes={c:dict(timely=n if c!='E2' else timely-1500)
                    for c,n in L.M.S.EXPECTED_COUNTS.items()}
                results.append(dict(role='EVAL',arm=arm,phase=phase,generated=11500,
                    source_sha256='technical_only',classes=classes,timely=timely))
        self.assertEqual(d.conclude(results[:13],p)['decision'],'INCOMPLETE__NO_SCIENTIFIC_EXCLUSION')
        self.assertEqual(d.conclude(results,p)['decision'],'NO_REGISTERED_JOINT_SIGNAL__STOP_THIS_RECIPE')

    def test_real_guard_is_portably_serialized_with_complete_episode(self):
        d=importlib.import_module('r20_6g_tsn.artifacts.kj1_scenario_learning_readiness_v1_20261103.diagnostic')
        a=learner();a.guard=d.BudgetGuard(dict(total_wall_seconds=7200,
            closeout_reserve_seconds=120,rss_bytes=2*1024**3,committed_bytes=4*1024**3))
        e=L.LearningEpisode(fixture_source(),phase=0,learner=a,collect=True,
            horizon=6*R.MS,scope='technical_subset')
        e.step();restored=L.LearningEpisode.restore_bytes(e.checkpoint_bytes())
        self.assertEqual(restored.learner.guard.start,a.guard.start)
        self.assertEqual(L.learner_digest(restored.learner),L.learner_digest(a))

    def test_independent_supervisor_kills_only_its_harmless_child_at_cap(self):
        s=importlib.import_module('r20_6g_tsn.artifacts.kj1_scenario_learning_readiness_v1_20261103.supervise')
        child=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(5)'],
            creationflags=subprocess.CREATE_NO_WINDOW)
        r=s.supervise(child,deadline=time.perf_counter()+.25,
            limits=dict(rss_bytes=256*1024**2,committed_bytes=512*1024**2),heartbeat=lambda x:None)
        self.assertTrue(r['confirmed_exited'])
        self.assertEqual(r['forced_stop_reason'],'HARD_WALL_CAP')
        self.assertIsNotNone(child.poll())


if __name__=='__main__':
    unittest.main()
