"""Unit tests for P1-B1 (`AsymCredit_CPPO` & `ShieldInLoop_r5_CPPO`)."""
from __future__ import annotations

from dataclasses import replace
import math
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import ExactCreditCMDPCollector
from r20_6g_tsn.std_rl.cppo_tuned_v46 import bu4_actor_fused_ppo_step
from r20_6g_tsn.std_rl.p1_credit_baselines import DelayedCreditCMDPCollector
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import AsymCreditCMDPCollector, train_p1_b1_seed
from r20_6g_tsn.std_rl.run_p1_1_2_study import verify_all_83_prior_locks_untouched
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG


class TestP1MainlineBBackbone(unittest.TestCase):
    def test_01_all_83_frozen_locks_intact(self) -> None:
        verify_all_83_prior_locks_untouched()

    def test_02_asym_credit_exact_2x2_parity_conservation_and_zero_staleness(self) -> None:
        """Verify `AsymCredit` has exact step-by-step reward parity with `v4.6` (`ExactCredit`),
        exact step-by-step cost parity with `UnifBack_3`, `< 1e-12` total conservation vs `Naive`,
        and strictly bounded lags (`async <= 1`, `cost <= 2`, zero cross-cycle staleness).
        """
        dim_a = num_hlg_policy_params()
        ns = "test_p1b1_parity"
        theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
        theta[222], theta[223], theta[224] = -0.50, 0.0, 1.55

        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        sp = SeedSplitConfig()
        regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

        for idx, rg in enumerate(regimes):
            ep_id = 10 + idx * 7
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg)

            c_asy = AsymCreditCMDPCollector(theta, 0.45, ns, idx + 1, cost_lookback_k=3, shield_r_deploy=-1)
            c_v46 = ExactCreditCMDPCollector(theta, 0.45, ns, idx + 1)
            c_uni = DelayedCreditCMDPCollector(theta, 0.45, ns, idx + 1, credit_mode="uniform_k", lookback_k=3)
            c_nav = DelayedCreditCMDPCollector(theta, 0.45, ns, idx + 1, credit_mode="naive")

            run_episode("train", ep_id, cfg, c_asy, sp, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            run_episode("train", ep_id, cfg, c_v46, sp, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            run_episode("train", ep_id, cfg, c_uni, sp, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            run_episode("train", ep_id, cfg, c_nav, sp, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            c_uni.flush_residual_credit()
            c_nav.flush_residual_credit()

            self.assertEqual(len(c_asy.transitions), len(c_v46.transitions))
            self.assertEqual(len(c_asy.transitions), len(c_uni.transitions))
            self.assertEqual(len(c_asy.transitions), len(c_nav.transitions))

            # Step-by-step reward parity with `ExactCredit` (`v4.6`) & step-by-step cost parity with `UnifBack_3`
            for t_a, t_v, t_u in zip(c_asy.transitions, c_v46.transitions, c_uni.transitions):
                self.assertAlmostEqual(t_a.step_reward, t_v.step_reward, places=11)
                self.assertAlmostEqual(t_a.step_cost, t_u.step_cost, places=11)

            # Exact total conservation vs `Naive`
            tot_r_asy = sum(t.step_reward for t in c_asy.transitions) + c_asy._unattributed_async_rew
            tot_r_nav = sum(t.step_reward for t in c_nav.transitions)
            tot_c_asy = sum(t.step_cost for t in c_asy.transitions) + c_asy._pending_miss_c
            tot_c_nav = sum(t.step_cost for t in c_nav.transitions)
            self.assertLess(abs(tot_r_asy - tot_r_nav), 1e-11)
            self.assertLess(abs(tot_c_asy - tot_c_nav), 1e-11)

            # Strictly bounded zero-staleness lags
            self.assertLessEqual(c_asy.max_async_attr_lag, 1)
            self.assertLessEqual(c_asy.max_cost_attr_lag, 2)
            self.assertEqual(c_asy.n_shield_forced_picks, 0)

    def test_03_shield_in_loop_horizon_scaling_and_exact_on_policy_kl_zero(self) -> None:
        dim_a = num_hlg_policy_params()
        ns = "test_p1b1_shield"
        theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
        theta[222], theta[223], theta[224] = -0.50, 0.0, 1.55

        # Check proportional horizon scaling on 2s vs 5s configs
        cfg_2s = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        cfg_5s = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        c2 = AsymCreditCMDPCollector(theta, 0.45, ns, 1, shield_r_deploy=5)
        c2.reset(cfg_2s)
        c5 = AsymCreditCMDPCollector(theta, 0.45, ns, 1, shield_r_deploy=5)
        c5.reset(cfg_5s)
        for u in range(cfg_2s.num_ues):
            nm = cfg_2s.class_of_ue(u).name
            if nm == "motion_plc":
                self.assertEqual(c2._shield_r_eff[u], 2)
                self.assertEqual(c2._allowed_budget[u], 2)
                self.assertEqual(c5._shield_r_eff[u], 5)
            elif nm == "vision_sensor":
                self.assertEqual(c2._shield_r_eff[u], 2)
                self.assertEqual(c2._allowed_budget[u], 5)
                self.assertEqual(c5._shield_r_eff[u], 5)

        # Run a full shielded rollout and verify active shielding + exact on-policy KL == 0 at same theta
        sp = SeedSplitConfig()
        res = run_episode("train", 15, cfg_2s, c2, sp, False)
        self.assertGreater(c2.n_shield_forced_picks, 50)
        self.assertGreater(c2.n_rl_sampled_picks, 100)
        self.assertGreater(len(c2.transitions), 100)
        self.assertGreaterEqual(res.class_timely_rate["motion_plc"], 0.98)

        g_a = [0.0] * dim_a
        for tr in c2.transitions:
            ks, kn = bu4_actor_fused_ppo_step(
                theta, tr.elig_feats, tr.picks, 0.45, 1.0, 0.2, 1.0, 0.0, g_a, v_max=E3_7_V_MAX
            )
            self.assertGreater(kn, 0)
            self.assertLess(abs(ks), 1e-11)
        self.assertTrue(all(math.isfinite(g) for g in g_a))

    def test_04_mini_smoke_train_both_arms(self) -> None:
        mini_cfg = replace(V46_EC_CPPO_VQ_CFG, iterations=2, episodes_per_iter=3, n_val_evals=2, train_episode_ms=1_000, val_episode_ms=2_000)
        th_a, m_a = train_p1_b1_seed("asym_credit", 11, mini_cfg)
        th_s, m_s = train_p1_b1_seed("shield_in_loop_r5", 11, mini_cfg)
        self.assertEqual(len(th_a), num_hlg_policy_params())
        self.assertEqual(len(th_s), num_hlg_policy_params())
        self.assertTrue(all(math.isfinite(v) for v in th_a + th_s))
        self.assertEqual(m_a["shield_forced_picks"], 0)
        self.assertGreater(m_s["shield_forced_picks"], 50)
        self.assertGreater(m_s["shield_pick_frac"], 0.05)
        self.assertLess(m_s["shield_pick_frac"], 0.70)


if __name__ == "__main__":
    unittest.main()
