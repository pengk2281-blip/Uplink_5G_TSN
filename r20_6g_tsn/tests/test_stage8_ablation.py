"""Matched optimizer/input controls, checkpoint sources and actor causality."""
import copy
import json
from pathlib import Path
import unittest
from r20_6g_tsn.experiments.stage8_protocol import PACK,settings,runtime_bindings,DATA,scenarios
from r20_6g_tsn.mechanisms.vq_environment import VQEnvironment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.verification.stage7_integrity import ROOT,sha
from r20_6g_tsn.verification.stage7_readiness import verified_stage7
from rl_training.ppo_runtime import PPO
from rl_training.stage8_vq_runtime import Stage8PPO


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=load_model_config();cls.recipe=settings()

    def test_inherited_PPO_and_GAE_update_not_replaced(self):
        self.assertIs(Stage8PPO.update,PPO.update)
        self.assertIs(Stage8PPO.act,PPO.act)

    def test_only_registered_network_input_width_differs(self):
        original=PPO(seed=42).config
        for arm in ('A','A_pad','B','C','C_calibrated'):
            actual=Stage8PPO(arm,seed=42).config
            diff={k for k in actual if actual[k]!=original[k]}
            self.assertEqual(diff,set() if arm=='A' else {'observation_dim'})

    def test_expanded_state_arms_have_same_initial_parameters(self):
        values=[Stage8PPO(arm,seed=7).parameter_digest() for arm in ('A_pad','B','C','C_calibrated')]
        self.assertEqual(len(set(values)),1)

    def test_training_all_15_runs_same_budget(self):
        r=json.loads((PACK/'training/review.json').read_text(encoding='utf-8'))
        self.assertTrue(r['passed']);self.assertEqual(len(r['results']),15)
        self.assertTrue(all(x['episodes']==24 and x['decision_steps']==624 and x['updates']==96 for x in r['results']))

    def test_training_disjoint_from_evaluation_IDs(self):
        ids={p.packet_id for s in scenarios(DATA) for p in s.packets}
        from r20_6g_tsn.experiments.stage7_suite import load_suite
        _,suite=load_suite();other={p.packet_id for s,*_ in suite for p in s.packets}
        self.assertFalse(ids.intersection(other))

    def test_same_seed_training_repeats_exactly(self):
        for arm in self.recipe['variants']:
            base=PACK/'training'/arm
            for filename in ('initial.pt','last.pt','logs.json','manifest.json'):
                self.assertEqual(sha(base/'seed42'/filename),sha(base/'seed42_repeat'/filename))

    def test_beta_zero_matches_state_only_training(self):
        b=json.loads((PACK/'training/B/seed42/manifest.json').read_text(encoding='utf-8'))
        zero=json.loads((PACK/'sensitivity/beta_0/manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(b['final_parameter_sha256'],zero['final_parameter_sha256'])
        self.assertEqual(b['logs_sha256'],zero['logs_sha256'])

    def test_beta_one_same_checkpoint_as_guidance(self):
        c=json.loads((PACK/'training/C/seed42/manifest.json').read_text(encoding='utf-8'))
        one=json.loads((PACK/'sensitivity/beta_1/manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(c['last_sha256'],one['last_sha256'])

    def test_calibration_uses_different_trace_and_is_constant(self):
        r=json.loads((PACK/'calibration/review.json').read_text(encoding='utf-8'))
        self.assertFalse(r['evaluation_used']);self.assertEqual(r['total'],36)
        self.assertTrue(r['constant_confidence_is_equivalent_to_beta_rescaling'])

    def test_checkpoint_binding_tamper_rejected(self):
        path=PACK/'training/B/seed42'
        manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
        wrong=copy.deepcopy(manifest['bindings']);wrong['calibration_sha256']='0'*64
        with self.assertRaises(ValueError):Stage8PPO.load(path/'last.pt',expected_bindings=wrong)

    def test_learned_actor_and_critic_cannot_see_future_failure(self):
        path=PACK/'training/B/seed42'
        manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
        actor=Stage8PPO.load(path/'last.pt',expected_bindings=manifest['bindings'])
        values=[]
        for outcomes in ((True,True),(False,False)):
            env=VQEnvironment(self.c,'B',self.recipe)
            obs,_=env.reset(Scenario('same','causal',(PacketSpec('p',0,30720),),(('p',outcomes),)))
            values.append((obs,actor.probabilities(obs),actor.act(obs,deterministic=True)))
        self.assertEqual(values[0],values[1])

    def test_future_packet_not_in_VQ_state(self):
        values=[]
        for extra in ((),(PacketSpec('future',122880,30720),)):
            ps=(PacketSpec('p',0,30720),)+extra
            s=Scenario('same','causal',ps,tuple((p.packet_id,(True,True)) for p in ps))
            env=VQEnvironment(self.c,'B',self.recipe);obs,_=env.reset(s);values.append(obs)
        self.assertEqual(*values)

    def test_all_prior_bound_files_and_external_runtime_unchanged(self):
        m=json.loads((PACK/'entry/manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(all(sha(ROOT/p)==h for p,h in m['root_hashes'].items()))
        self.assertTrue(verified_stage7())

    def test_current_checkpoint_sources_match_recipe(self):
        bound=runtime_bindings()
        for arm in self.recipe['variants']:
            for seed in self.recipe['training_seeds']:
                m=json.loads((PACK/'training'/arm/f'seed{seed}/manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(m['bindings']['stage8_runtime_hashes'],bound['stage8_runtime_hashes'])


if __name__=='__main__':unittest.main()
