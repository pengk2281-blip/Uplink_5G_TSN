"""Red-team arithmetic, causal-input, reward and current test-isolation checks."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.rl.interfaces import observe
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.tests.test_stage6_env import run_first
from r20_6g_tsn.verification.stage7_bounds import independent_path, next_boundary, rate_bounds, reward_audit, audit_report
from r20_6g_tsn.verification.stage7_integrity import PACK, WORKSPACE, protection_review, successor_binding
from r20_6g_tsn.verification.stage7_freeze import verify_freeze
from r20_6g_tsn.experiments.stage7_suite import load_suite, overlay
from r20_6g_tsn.experiments.run_stage7 import semantic_value
from rl_training.ppo_runtime import PPO
from rl_training.train_ppo import bindings


def scenario(outcomes=(True,True), generation=0, deadline=30720, extra=()):
    specs = (PacketSpec('p', generation, deadline),)+tuple(extra)
    return Scenario('probe', 'finite red-team case', specs,
        tuple((p.packet_id, outcomes) for p in specs))


class Stage7ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config()
        cls.recipe, cls.suite = load_suite()
        cls.review = json.loads((PACK/'evaluation/review.json').read_text(encoding='utf-8'))

    def test_test_only_successors_preserve_exact_history(self):
        r = protection_review()
        self.assertTrue(r['passed'])
        self.assertEqual(set(r['changed_live_files']), {'tests/test_parameter_contract.py','verification/fdrs_semantics.py'})
        self.assertTrue(all(r['historical_exact_bytes'].values()))

    def test_model_changes_cannot_use_test_successor_exception(self):
        self.assertFalse(successor_binding('model/config.py', '0'*64))
        self.assertFalse(successor_binding('tests/test_parameter_contract.py', '0'*64))

    def test_fixture_explicit_without_runtime_loader_patch(self):
        from r20_6g_tsn.tests.test_parameter_contract import ParameterContractTests
        test = ParameterContractTests('test_arbitrary_populated_legacy_fields_cannot_enable_training')
        with patch('r20_6g_tsn.check_migration.load_stage_status', side_effect=AssertionError('implicit gate loading forbidden')):
            # Explicit fixture obtains its status through the test's own alias,
            # then passes stages to production; no production loader is used.
            result = unittest.TestResult(); test.run(result)
        self.assertFalse(result.errors); self.assertFalse(result.failures)

    def test_radio_and_CQF_independent_rates(self):
        r = rate_bounds(self.config)
        self.assertEqual(r['radio_attempts_per_second'],2000)
        self.assertEqual(r['cqf_packets_per_second'],8000)
        self.assertEqual(r['wire_packets_per_cycle'],18)
        self.assertAlmostEqual(r['iid_offered_packets_attempt_budget_per_second'],2000/1.1)

    def test_first_path_independent(self):
        p = independent_path(self.config)
        self.assertEqual((p['delivery'],p['entry'],p['service']), (19200,12512,15360))

    def test_retry_path_independent_zero_final_margin(self):
        p = independent_path(self.config, attempts=2)
        self.assertEqual((p['delivery'],p['entry'],p['entry_margin'],p['deadline_margin']), (30720,25680,1200,0))
        self.assertEqual(p['attempts'][1]['ready'],20292)

    def test_invalid_retry_count_rejected(self):
        for n in (0,3,True):
            with self.assertRaises(ValueError): independent_path(self.config,attempts=n)

    def test_strict_CQF_boundary_tick(self):
        self.assertEqual(next_boundary(26879,3840,0),26880)
        self.assertEqual(next_boundary(26880,3840,0),30720)

    def test_forwarding_boundary_requires_1200_ticks_not_zero(self):
        before = independent_path(replace(self.config, forwarding_ticks=self.config.forwarding_ticks+1199), attempts=2)
        equal = independent_path(replace(self.config, forwarding_ticks=self.config.forwarding_ticks+1200), attempts=2)
        self.assertEqual(before['delivery'],30720)
        self.assertEqual(equal['delivery'],34560)

    def test_feedback_25us_loses_second_opportunity(self):
        p = independent_path(replace(self.config,feedback_ticks=self.config.feedback_ticks+768),attempts=2)
        self.assertGreater(p['delivery'],30720)
        self.assertEqual(p['attempts'][1]['start'],38408)

    def test_arrival_phase_565_loses_first_window(self):
        before=independent_path(self.config,564,2)
        after=independent_path(self.config,565,2)
        self.assertLessEqual(before['delay'],30720)
        self.assertGreater(after['delay'],30720)
        self.assertEqual(after['attempts'][0]['start'],20856)

    def test_8PRB_not_enough_for_one_PDU(self):
        v = overlay({'p':'0.1','prbs':8},self.config)
        self.assertEqual(v['budget_bits'],228)
        self.assertLess(v['budget_bits'],256)

    def test_suite_precommitted_count_and_three_trace_seeds(self):
        self.assertEqual(len(self.suite),83)
        self.assertEqual(self.recipe['trace_seeds'],[101,202,303])
        self.assertEqual(set(self.recipe['methods']),{'FIFO','EDF','FDRS_A','FDRS_B','PPO_without_VQ'})

    def test_all_415_same_environment_and_exact_repeat(self):
        self.assertTrue(self.review['passed'])
        self.assertEqual(self.review['policy_replays'],415)
        self.assertTrue(all(self.review['fairness_checks'].values()))
        self.assertTrue(all(r['checks']['exact_repeated_semantic_trace'] for m in self.review['checks'].values() for r in m.values()))

    def test_CQF_background_burst_expected_overflow_not_engine_failure(self):
        m = self.review['descriptive_metrics']['CQF_background_burst_101']['PPO_without_VQ']['metrics']
        self.assertEqual(m['generated'],16); self.assertEqual(m['cqf_overflow'],8)
        self.assertEqual(m['on_time'],8)

    def test_correlated_error_metadata_not_iid_claim(self):
        data = json.loads((WORKSPACE/'scenarios/stage7_evaluation.json').read_text(encoding='utf-8'))
        cases = [c for c in data['cases'] if c['definition']=='correlated_attempt_errors']
        self.assertEqual(len(cases),3)
        self.assertTrue(all(seq[0]==seq[1] for c in cases for seq in c['outcomes'].values()))

    def test_TB_future_does_not_change_observation_mask_actor_or_critic(self):
        actor = PPO.load(WORKSPACE/'artifacts/stage6/training/seed42/last.pt', expected_bindings=bindings())
        records = []
        for seq in ((True,True),(False,True),(False,False)):
            env = R20Environment(self.config); obs,_ = env.reset(scenario(seq))
            records.append((obs, actor.probabilities(obs), actor.act(obs,deterministic=True)))
        self.assertEqual(records[0],records[1]); self.assertEqual(records[0],records[2])

    def test_future_arrival_does_not_change_observation_or_mask(self):
        observations=[]
        for extra in ((),(PacketSpec('future',61440,30720),)):
            env=R20Environment(self.config); obs,_=env.reset(scenario(extra=extra)); observations.append(obs)
        self.assertEqual(*observations)

    def test_hidden_CQF_state_does_not_change_reachability_mask(self):
        env=R20Environment(self.config); obs,_=env.reset(scenario())
        env._sim.cqf.collecting[999]=[('private_future',672,999)]
        context,_=env._sim._context(env._paused)
        self.assertEqual(obs,observe(context,self.config,env.rl_config))

    def test_reward_success_and_episode_tail_exact_events(self):
        _,report=run_first(scenario(),self.config)
        audit=reward_audit(report)
        self.assertTrue(audit['passed']);self.assertEqual(audit['total_on_time_delivery_events'],1)
        self.assertEqual(sum(s['reward'] for s in report['rl_steps']),1)

    def test_idle_does_not_repeat_old_delivery_credit(self):
        env=R20Environment(self.config);obs,info=env.reset(scenario(extra=(PacketSpec('later',122880,30720),)))
        selected=False
        while not info['terminated']:
            action=1 if not selected and obs.action_mask[1] else 0
            if action: selected=True
            obs,_,done,_,_=env.step(action);info={'terminated':done}
        report=env.report();self.assertTrue(reward_audit(report)['passed'])
        self.assertEqual(report['rl_reward_sum'],1)
        self.assertEqual(sum(s['reward']>0 for s in report['rl_steps']),1)

    def test_double_failure_zero_reward_full_denominator(self):
        _,r=run_first(scenario((False,False)),self.config)
        self.assertTrue(reward_audit(r)['passed']);self.assertEqual(r['rl_reward_sum'],0)
        self.assertEqual(r['metrics']['on_time_fraction'],[0,1])

    def test_late_gateway_delivery_never_rewarded(self):
        s=Scenario('late','CQF only',(PacketSpec('p',0,7680),),(),(('p',3840),))
        _,r=run_first(s,self.config)
        self.assertEqual(r['metrics']['late_delivered'],1);self.assertEqual(r['rl_reward_sum'],0)
        self.assertTrue(reward_audit(r)['passed'])

    def test_duplicate_reward_red_team_rejected(self):
        _,r=run_first(scenario(),self.config)
        r['rl_steps'][0]['reward']+=1
        self.assertFalse(reward_audit(r)['passed'])

    def test_fake_early_delivery_red_team_rejected(self):
        s=scenario();_,r=run_first(s,self.config)
        r['packets']['p']['delivery_tick']=1
        self.assertFalse(audit_report(r,s,self.config)['passed'])

    def test_semantic_comparison_excludes_only_CPU(self):
        a={'events':[{'tick':1}],'decision_cost':{'total_ns':1},'cpu_ns':2}
        b=copy.deepcopy(a);b['cpu_ns']=999;b['decision_cost']['total_ns']=999
        self.assertEqual(semantic_value(a),semantic_value(b))
        b['events'][0]['tick']=2
        self.assertNotEqual(semantic_value(a),semantic_value(b))

    def test_three_initialization_seeds_finite_nonidle_and_entropy(self):
        r=json.loads((PACK/'training/stability_review.json').read_text(encoding='utf-8'))
        self.assertTrue(r['passed']);self.assertEqual(r['seeds'],[42,7,19])
        self.assertTrue(r['seed19_repeat_byte_identical'])

    def test_FDRS_limitations_not_relabelled(self):
        self.assertIn('paper-level reimplementation',self.recipe['FDRS_label'])
        self.assertIn('R1 timing assumption',self.recipe['FDRS_label'])
        self.assertFalse(self.review['performance_conclusions'])

    def test_without_VQ_freeze_rejects_changed_runtime_digest(self):
        f=json.loads((PACK/'baseline_freeze.json').read_text(encoding='utf-8'))
        self.assertTrue(verify_freeze(f)['passed'])
        f['files']['r20_6g_tsn/rl/interfaces.py']='0'*64
        self.assertFalse(verify_freeze(f)['passed'])

    def test_strict_G7_detects_external_numerical_runtime_change(self):
        from r20_6g_tsn.verification.stage7_readiness import verified_stage7
        with patch('r20_6g_tsn.verification.stage7_readiness.verified_gate',return_value=True), \
             patch('r20_6g_tsn.verification.stage7_readiness.verify_freeze',return_value={'passed':False}):
            self.assertFalse(verified_stage7())

    def test_strict_G7_requires_real_receipt_not_only_freeze(self):
        from r20_6g_tsn.verification.stage7_readiness import verified_stage7
        with patch('r20_6g_tsn.verification.stage7_readiness.verified_gate',return_value=False):
            self.assertFalse(verified_stage7())


if __name__=='__main__':
    unittest.main()
