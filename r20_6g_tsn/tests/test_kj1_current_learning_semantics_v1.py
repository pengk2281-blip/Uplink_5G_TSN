"""Current learner/kernel contract checks; hand fixtures, no science updates.

The initial empty grant is deliberately issued as a legacy counterexample
setup. It is physically valid but outside the current reported-demand policy
menu. Later normal grants are selected from the actual current complete menu.
"""
from collections import defaultdict
from dataclasses import replace
import pickle
import unittest
import torch
from r20_6g_tsn.research import kj1_scenario_learning_efficiency_v1 as E
from r20_6g_tsn.tests.test_kj1_scenario_learning_bridge_v1 import public_fixture

L,M,R=E.L,E.M,E.R
UE=11


def fixture(*,generation=R.MS,phase=0,mode='IDEAL_STRUCTURE',outcomes=None):
    law,endpoint=M.binding(phase,scope='technical_subset')
    runtime=M.S.ScenarioRuntime(endpoints=endpoint,law=law,horizon_end_tick=6*R.MS,
        gateway_policy='causal_fifo',mode=mode,outcomes=outcomes)
    # Match the current CommonEpisode initialization, including its portable
    # audit factory; raw predecessor runtime uses a local lambda factory.
    runtime._rx=M.ActiveTimerRx.promote(runtime._rx)
    runtime._sr_audit=defaultdict(M.audit_deque)
    runtime.register_sources((M.C.SourceMessage(UE,'E2',generation,'technical_event',bytes(range(20))),))
    public=M.PublicState(law,endpoint,6*R.MS)
    return dict(runtime=runtime,public=public,port=M.DeltaPort(runtime))


def advance(env,tick):
    env['runtime'].advance(tick)
    records=env['port'].drain();env['public'].observe(tick,records)
    return records


def full_grant(public):
    return next(g for row in public.rows() if row[4]==12
                for g in (public.grant(UE,row),) if public.legal(g))


def submit(env,g,intent='new'):
    env['port'].submit(g,mode=intent);env['public'].commit(g)


def empty_prefix(phase=0):
    env=fixture(phase=phase);advance(env,0)
    first=full_grant(env['public'])
    assert UE not in env['public'].candidates()  # Outside actor menu: explicit counterexample setup.
    submit(env,first)
    advance(env,R.MS)
    return env,first


class CurrentLearningSemanticsTests(unittest.TestCase):
    def test_empty_feedback_then_current_both_arm_menus_are_fresh_and_timely(self):
        for phase in (0,1920):
            env,first=empty_prefix(phase);p=env['public'];runtime=env['runtime']
            self.assertIsNone(runtime._assembled[first.grant_id].pdu)
            self.assertNotIn(first.pid,runtime._ues[UE].buffers)
            self.assertNotIn(UE,p.candidates())
            self.assertFalse(p.ues[UE].completed)
            self.assertFalse(p.ues[UE].positive_bsr)
            self.assertFalse(runtime._cqf._finishes)
            advance(env,R.span(1,0,8)[0])
            self.assertIn(UE,p.candidates())
            menus=[E.build_menu(p,use_vq=v) for v in (False,True)]
            self.assertEqual(tuple(menus[0][0]),tuple(menus[1][0]))
            self.assertEqual(tuple(menus[0][0]),L.physical_options(p)[0])
            for grant in menus[0][0]:
                if grant is None:continue
                self.assertTrue(M.C.V3.ExplicitTimingRuntime._effective_new(runtime._ues[UE],grant,'new','C'))
            selected=M.CausalPolicy('DEADLINE').choose(p)
            self.assertIn(selected,tuple(menus[0][0]));self.assertEqual(selected.width,12)
            self.assertEqual(selected.pid,first.pid);self.assertNotEqual(selected.ndi,first.ndi)
            features=L.public_features(p,(selected,),use_vq=True)[0]
            self.assertGreater(features[10],0.);self.assertGreater(features[11],0.)
            submit(env,selected);advance(env,6*R.MS)
            actual=runtime._assembled[selected.grant_id]
            self.assertEqual(actual.mode,'new');self.assertTrue(actual.fresh)
            self.assertIsNotNone(actual.pdu)
            self.assertEqual(runtime.terminal_summary()['classes']['E2']['timely'],1)
            self.assertEqual(runtime._messages['technical_event'].deadline_tick,3*R.MS)
            self.assertEqual(runtime.costs['DCI'],2)
            self.assertEqual(runtime.costs['DG_reserved_PRB_symbols'],48)

    def test_empty_same_NDI_retry_label_is_new_in_current_kernel(self):
        env,first=empty_prefix();advance(env,R.span(1,0,8)[0])
        # Kernel regression, not an expansion of the actor's toggled-NDI menu.
        follow=replace(full_grant(env['public']),ndi=first.ndi)
        submit(env,follow,'retx');advance(env,6*R.MS)
        actual=env['runtime']._assembled[follow.grant_id]
        self.assertTrue(actual.fresh);self.assertEqual(actual.mode,'new')
        self.assertIsNotNone(actual.pdu)
        event=next(e for e in env['runtime'].timing_audit if e.get('key')==follow.grant_id and e['event']=='ASSEMBLY')
        self.assertEqual(event['scheduler_intent'],'retx')
        self.assertEqual(event['actual_harq_operation'],'new')

    def test_nonempty_same_NDI_is_true_retx_without_duplicate_delivery(self):
        env=fixture(generation=0);advance(env,0);first=full_grant(env['public'])
        submit(env,first);advance(env,R.MS)
        old=env['runtime']._assembled[first.grant_id].pdu
        self.assertIsNotNone(old)
        follow=replace(full_grant(env['public']),ndi=first.ndi)
        submit(env,follow,'new');advance(env,6*R.MS)
        actual=env['runtime']._assembled[follow.grant_id]
        self.assertFalse(actual.fresh);self.assertEqual(actual.mode,'retx')
        self.assertEqual(actual.pdu.raw,old.raw)
        feedback=next(row for _,row in env['runtime']._public if row.get('grant_id')==follow.grant_id)
        self.assertTrue(feedback['duplicate_HARQ'])
        self.assertEqual(env['runtime'].terminal_summary()['classes']['E2']['timely'],1)

    def test_empty_new_after_full_service_clears_old_buffer_and_cannot_resurrect_it(self):
        env=fixture(generation=0);advance(env,0);first=full_grant(env['public'])
        submit(env,first);advance(env,R.MS)
        second=full_grant(env['public']);self.assertNotEqual(first.ndi,second.ndi)
        submit(env,second,'retx');advance(env,2*R.MS)
        actual=env['runtime']._assembled[second.grant_id]
        self.assertTrue(actual.fresh);self.assertIsNone(actual.pdu)
        self.assertNotIn(second.pid,env['runtime']._ues[UE].buffers)
        third=full_grant(env['public']);self.assertEqual(third.ndi,first.ndi)
        submit(env,third);advance(env,6*R.MS)
        actual=env['runtime']._assembled[third.grant_id]
        self.assertTrue(actual.fresh);self.assertIsNone(actual.pdu)
        self.assertEqual(env['runtime'].terminal_summary()['classes']['E2']['timely'],1)

    def test_real_CRC_failure_is_not_empty_buffer_and_not_current_learner_domain(self):
        env=fixture(generation=0,mode='EXPLICIT_TECHNICAL',outcomes={'E1:0':False})
        advance(env,0);first=full_grant(env['public']);submit(env,first)
        # Do not feed a nonideal failure to the ideal-only public inference.
        env['runtime'].advance(R.MS)
        row=next(row for _,row in env['runtime']._public if row.get('grant_id')==first.grant_id)
        self.assertEqual(row['crc'],'FAIL_OR_DTX')
        self.assertIsNotNone(env['runtime']._ues[UE].buffers.get(first.pid))
        self.assertFalse(M.C.V3.ExplicitTimingRuntime._effective_new(env['runtime']._ues[UE],first,'new','C'))
        source=M.C.SourceMessage(UE,'E2',0,'domain',bytes(range(20)))
        for vq in (False,True):
            agent=E.ScenarioPPO(use_vq=vq,seed=0,max_buffer_bytes=2**20)
            episode=E.LearningEpisode((source,),phase=0,learner=agent,scope='technical_subset',horizon=6*R.MS)
            self.assertEqual(episode.runtime.mode,'IDEAL_STRUCTURE')

    def test_strict_public_feedback_boundary_and_no_private_feature_owner(self):
        env=fixture();advance(env,0);first=full_grant(env['public']);submit(env,first)
        ready=first.interval[1]+R.DECODE
        at=advance(env,ready)
        self.assertFalse(any(row.get('grant_id')==first.grant_id for _,row in at))
        after=advance(env,ready+1)
        self.assertTrue(any(row.get('grant_id')==first.grant_id for _,row in after))
        advance(env,R.span(1,0,8)[0])
        menu=E.build_menu(env['public'],use_vq=True)[1]
        self.assertFalse(any(k in vars(menu) for k in ('runtime','source','public','reward','owner')))

    def test_empty_feedback_checkpoint_continuation_and_sampling_are_reproducible(self):
        original,_=empty_prefix();restored=pickle.loads(pickle.dumps(original,protocol=5))
        agents=[E.ScenarioPPO(use_vq=True,seed=0,max_buffer_bytes=2**20) for _ in range(2)]
        choices=[]
        for env,agent in zip((original,restored),agents):
            advance(env,R.span(1,0,8)[0]);p=env['public']
            options,menu,_,_=E.build_menu(p,use_vq=True)
            choices.append([agent.select_menu(menu)[0] for _ in range(5)])
            submit(env,M.CausalPolicy('DEADLINE').choose(p));advance(env,6*R.MS)
        self.assertEqual(choices[0],choices[1])
        self.assertTrue(torch.equal(agents[0].generator.get_state(),agents[1].generator.get_state()))
        self.assertEqual(original['runtime'].trace,restored['runtime'].trace)
        self.assertEqual(original['runtime']._public,restored['runtime']._public)
        self.assertEqual(original['runtime'].costs,restored['runtime'].costs)
        self.assertEqual(original['public'].debt.snapshot(),restored['public'].debt.snapshot())

    def test_current_actor_sees_all_candidate_debts_not_a_single_legacy_summary(self):
        p=public_fixture();options,menu,_,_=E.build_menu(p,use_vq=True)
        rows=menu.features[torch.tensor(menu.inverse,dtype=torch.int64)]
        has={g.ue:[] for g in options if g is not None}
        for g,row in zip(options,rows):
            if g is not None:has[g.ue].append(bool(row[21:].abs().sum()))
        self.assertTrue(any(has[10]));self.assertFalse(any(has[12]))
        self.assertEqual(sum(g is None for g in options),1)
        agent=E.ScenarioPPO(use_vq=True,seed=0,max_buffer_bytes=2**20)
        self.assertEqual(sum(isinstance(x,torch.nn.Linear) for x in agent.model.actor),3)
        self.assertEqual(sum(isinstance(x,torch.nn.Tanh) for x in agent.model.actor),2)
        without=E.build_menu(p,use_vq=False)[1]
        self.assertFalse(bool(without.features[:,21:].abs().sum()))
        self.assertEqual(agent.updates,0)


if __name__=='__main__':unittest.main()
