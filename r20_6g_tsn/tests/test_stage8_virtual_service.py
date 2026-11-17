"""Manual debt arithmetic, delayed information, shadow counterexamples."""
from fractions import Fraction
from dataclasses import replace
import unittest
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.model.cqf_service import CQFService
from r20_6g_tsn.baselines.base_scheduler import FeedbackObservation
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.mechanisms.virtual_service import VirtualService,KnownPacket,CausalSnapshot,local_snapshot
from r20_6g_tsn.mechanisms.vq_environment import VQEnvironment

SETTINGS={'epsilon':'0.1','update_weight':'1','service_coefficient':'1','initial_debt':'0',
          'penalty_coefficient':'1','calibrated_confidence':'1'}


class VirtualServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=load_model_config()

    def packet(self,pid='p',deadline=30720):return KnownPacket(pid,'f',0,deadline,20)
    def snap(self,t,packets=(),reports=()):return CausalSnapshot(t,tuple(packets),tuple(reports))
    def feedback(self,t=13168,success=True,pid='p',attempt=1):return FeedbackObservation(pid,t,attempt,success)

    def test_no_violation_stays_zero(self):
        v=VirtualService(self.c);v.advance(self.snap(30720,[self.packet()],[self.feedback()]))
        self.assertEqual(v.debts['f'],0);self.assertEqual(v.settlements[0]['M'],0)

    def test_three_misses_accumulate_27_over_10(self):
        v=VirtualService(self.c)
        v.advance(self.snap(30720,[self.packet(str(i)) for i in range(3)]))
        self.assertEqual(v.debts['f'],Fraction(27,10))

    def test_success_decreases_prior_debt(self):
        v=VirtualService(self.c,initial='1')
        v.advance(self.snap(30720,[self.packet()],[self.feedback()]))
        self.assertEqual(v.debts['f'],Fraction(9,10));self.assertEqual(v.last_pressure,Fraction(-1,10))

    def test_nonnegative_and_same_batch_no_order_dependence(self):
        states=[]
        for packets in ([self.packet('a'),self.packet('b')],[self.packet('b'),self.packet('a')]):
            v=VirtualService(self.c);v.advance(self.snap(30720,packets,[self.feedback(pid='a')]))
            states.append(v.debts['f'])
        self.assertEqual(states,[Fraction(4,5)]*2)

    def test_empty_UL_does_not_spend_violation_budget(self):
        v=VirtualService(self.c,initial='1');v.advance(self.snap(7688,[self.packet()]))
        v.advance(self.snap(20856,[self.packet()]));self.assertEqual(v.debts['f'],1)

    def test_same_history_same_VQ(self):
        a=VirtualService(self.c);b=VirtualService(self.c)
        for t in (7688,20856,30720):
            s=self.snap(t,[self.packet()]);a.advance(s);b.advance(s)
        self.assertEqual(a.trajectory,b.trajectory)

    def test_reset_clears_debt_and_prediction_and_credit(self):
        v=VirtualService(self.c);v.advance(self.snap(30720,[self.packet()]));v.reset()
        self.assertEqual((v.clock,v.known,v.debts,v.settled),(0,{}, {},set()))

    def test_at_deadline_exact_retry_success_not_violation(self):
        v=VirtualService(self.c)
        v.advance(self.snap(30720,[self.packet()],[self.feedback(success=False),self.feedback(26336,attempt=2)]))
        self.assertEqual(v.predictions(30720)['p']['delivery'],30720)
        self.assertEqual(v.settlements[0]['M'],0)

    def test_late_predicted_delivery_remains_violation(self):
        v=VirtualService(self.c)
        v.advance(self.snap(30720,[self.packet(deadline=19199)],[self.feedback()]))
        self.assertEqual(v.settlements[0]['M'],1)

    def test_double_fail_one_violation_once(self):
        v=VirtualService(self.c);s=self.snap(30720,[self.packet()],[self.feedback(success=False),self.feedback(26336,False,attempt=2)])
        v.advance(s);v.advance(s)
        self.assertEqual(v.debts['f'],Fraction(9,10));self.assertEqual(len(v.settlements),1)

    def test_feedback_after_deadline_not_backfilled(self):
        v=VirtualService(self.c)
        v.advance(self.snap(40000,[self.packet(deadline=13000)],[self.feedback()]))
        self.assertEqual(v.settlements[0]['M'],1);self.assertEqual(v.settlements[0]['unconfirmed_ids'],['p'])

    def test_future_report_rejected(self):
        v=VirtualService(self.c)
        with self.assertRaises(ValueError):v.advance(self.snap(100,[self.packet()],[self.feedback()]))

    def test_future_arrival_and_noninteger_clock_rejected(self):
        v=VirtualService(self.c)
        with self.assertRaises(ValueError):v.advance(self.snap(0,[replace(self.packet(),generation_tick=1)]))
        with self.assertRaises(ValueError):v.advance(self.snap(.5))

    def test_shadow_pending_and_service(self):
        v=VirtualService(self.c)
        v.advance(self.snap(13168,[self.packet()],[self.feedback()]));self.assertEqual(v.trajectory[-1]['R'],1)
        v.advance(self.snap(19200,[self.packet()],[self.feedback()]));self.assertEqual(v.trajectory[-1]['R'],0)

    def test_same_CQF_batch_shadow_capacity_boundary(self):
        v=VirtualService(self.c)
        v.advance(self.snap(30720,[self.packet('a'),self.packet('b')],[self.feedback(pid='a'),self.feedback(pid='b')]))
        self.assertEqual(v.predictions(30720)['a']['delivery'],19200)
        self.assertTrue(v.predictions(30720)['b']['predicted_rejection'])

    def test_hidden_background_indistinguishable_but_true_loss_differs(self):
        v=VirtualService(self.c);v.advance(self.snap(30720,[self.packet()],[self.feedback()]))
        empty=CQFService(self.c);busy=CQFService(self.c)
        self.assertNotIn('rejected',empty.enqueue('p',12512,672))
        busy.enqueue('hidden',12511,672)
        self.assertEqual(busy.enqueue('p',12512,672)['rejected'],'cqf_buffer_overflow')
        self.assertEqual(v.settlements[0]['M'],0) # conditional proxy, not oracle

    def test_local_publisher_does_not_read_private_results(self):
        env=R20Environment(self.c)
        s=Scenario('probe','test',(PacketSpec('p',0,30720),), (('p',(True,True)),))
        env.reset(s)
        before=local_snapshot(env)
        env._sim.cqf=None;env._sim.outcomes=None;env._sim.packets=None
        self.assertEqual(local_snapshot(env),before)

    def test_future_TB_outcomes_do_not_change_state_or_mask(self):
        values=[]
        for outcomes in ((True,True),(False,True),(False,False)):
            env=VQEnvironment(self.c,'B',SETTINGS)
            obs,_=env.reset(Scenario('probe','test',(PacketSpec('p',0,30720),),(('p',outcomes),)))
            values.append(obs)
        self.assertEqual(values[0],values[1]);self.assertEqual(values[1],values[2])

    def test_all_arms_keep_original_action_mask(self):
        records=[]
        s=Scenario('probe','test',(PacketSpec('p',0,30720),),(('p',(False,True)),))
        for arm in ('A','A_pad','B','C','C_calibrated'):
            env=VQEnvironment(self.c,arm,SETTINGS);obs,info=env.reset(s)
            masks=[]
            while not info['terminated']:
                masks.append(obs.action_mask);a=1 if obs.action_mask[1] else 0
                obs,_,done,_,_=env.step(a);info={'terminated':done}
            records.append((masks,env.report()['events']))
        self.assertTrue(all(r==records[0] for r in records))

    def test_proxy_episode_tail_accounts_all_generated_radio_packets(self):
        env=VQEnvironment(self.c,'C',SETTINGS)
        s=Scenario('probe','test',(PacketSpec('p',0,30720),),(('p',(False,False)),))
        obs,info=env.reset(s)
        while not info['terminated']:
            obs,_,done,_,_=env.step(1 if obs.action_mask[1] else 0);info={'terminated':done}
        r=env.report();self.assertEqual(r['proxy_packet_count'],1);self.assertEqual(r['proxy_miss_count'],1)
        self.assertEqual(r['metrics']['generated'],1)

    def test_state45_pad14_zeros(self):
        env=VQEnvironment(self.c,'A_pad',SETTINGS)
        obs,_=env.reset(Scenario('probe','test',(PacketSpec('p',0,30720),),(('p',(True,True)),)))
        self.assertEqual(len(obs.features),45);self.assertEqual(obs.features[-14:],(0.0,)*14)

    def test_weight_service_initial_have_explicit_math(self):
        v=VirtualService(self.c,weight='.5',service_coefficient='2',initial='1')
        v.advance(self.snap(30720,[self.packet()]))
        self.assertEqual(v.debts['f'],Fraction(7,5))

    def test_old_ratio_claim_counterexample(self):
        real=max(0,10+10-10);shadow=max(0,10-10);sigma=Fraction(10,20)
        self.assertNotEqual(Fraction(shadow,real),1-sigma)


if __name__=='__main__':unittest.main()
