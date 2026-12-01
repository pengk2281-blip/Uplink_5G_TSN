"""Unit Tests for P1-1 Delayed-Credit Baselines & P1-2 Linear Index / Hybrid CG+EDF Policies."""
from __future__ import annotations

import math
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep, _softmax, _softplus
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import ExactCreditCMDPCollector
from r20_6g_tsn.std_rl.p1_cpg_v2 import CycleScopedCPGCollector
from r20_6g_tsn.std_rl.p1_credit_baselines import (
    RD_IN,
    DelayedCreditCMDPCollector,
    num_rd_params,
    rd_mlp_backward_add,
    rd_mlp_forward,
    redistribute_causal_window_rd,
)
from r20_6g_tsn.std_rl.p1_linear_and_hybrid import (
    HYBRID_SLACK_DIM,
    HYBRID_STRICT_DIM,
    LIN_IDX_DIM,
    LIN_IDX_PRB_OFF,
    LIN_IDX_VQ_OFF,
    HybridCGSlackAwareTunedEDFPolicy,
    HybridCGStrictTunedEDFPolicy,
    HybridSlackCounterfactualAuditPolicy,
    LinearCounterfactualAuditPolicy,
    LinearIndexOARCPolicy,
    linear_actor_forward_ue,
    linear_actor_fused_ppo_step,
)
from r20_6g_tsn.std_rl.run_p1_1_2_study import (
    P1_DEV64_EPISODES,
    verify_all_83_prior_locks_untouched,
)


class TestP1CreditAndIndex(unittest.TestCase):
    def test_01_all_83_frozen_locks_untouched_and_dev64_disjoint(self) -> None:
        self.assertEqual(verify_all_83_prior_locks_untouched(), 83)
        self.assertEqual(len(P1_DEV64_EPISODES), 64)
        self.assertEqual(set(P1_DEV64_EPISODES) & set(DEV_EPISODES), set())
        self.assertTrue(all(1016 <= ep < 2000 for ep in P1_DEV64_EPISODES))

    def test_02_exact_reward_and_cost_conservation_across_all_credit_modes(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        seed_cfg = SeedSplitConfig()
        th = [0.08 * keyed_normal("ut_p1_cons", 0, d) for d in range(num_hlg_policy_params())]
        th[222], th[223], th[224] = -0.5, 0.0, 1.55
        psi_r = [0.1 * keyed_normal("ut_rd_r", 0, d) for d in range(num_rd_params())]
        psi_c = [0.1 * keyed_normal("ut_rd_c", 0, d) for d in range(num_rd_params())]

        c_cpg = ExactCreditCMDPCollector(th, 0.25, "ut_roll", 7, use_vq=True)
        c_nai = DelayedCreditCMDPCollector(th, 0.25, "ut_roll", 7, credit_mode="naive", use_vq=True)
        c_uni = DelayedCreditCMDPCollector(th, 0.25, "ut_roll", 7, credit_mode="uniform_k", lookback_k=3, use_vq=True)
        c_rd = DelayedCreditCMDPCollector(th, 0.25, "ut_roll", 7, credit_mode="learned_rd", use_vq=True)

        r0 = run_episode("train", 5, cfg, c_cpg, seed_cfg, False)
        r1 = run_episode("train", 5, cfg, c_nai, seed_cfg, False)
        r2 = run_episode("train", 5, cfg, c_uni, seed_cfg, False)
        r3 = run_episode("train", 5, cfg, c_rd, seed_cfg, False)
        self.assertAlmostEqual(r0.class_timely_rate["async_event"], r1.class_timely_rate["async_event"], places=12)
        self.assertAlmostEqual(r0.class_timely_rate["async_event"], r2.class_timely_rate["async_event"], places=12)
        self.assertAlmostEqual(r0.class_timely_rate["async_event"], r3.class_timely_rate["async_event"], places=12)

        c_nai.flush_residual_credit()
        c_uni.flush_residual_credit()
        c_rd.flush_residual_credit()
        c_cpg.transitions[-1].step_reward += c_cpg._unattributed_async_rew
        red_r = redistribute_causal_window_rd(c_rd.raw_settled_async_r, c_rd.rd_feats, psi_r, window=4)
        red_c = redistribute_causal_window_rd(c_rd.raw_settled_miss_c, c_rd.rd_feats, psi_c, window=4)

        tot_r_cpg = sum(tr.step_reward for tr in c_cpg.transitions)
        tot_r_nai = sum(tr.step_reward for tr in c_nai.transitions)
        tot_r_uni = sum(tr.step_reward for tr in c_uni.transitions)
        tot_r_rd = sum(tr.step_reward for tr in c_rd.transitions) + sum(red_r)
        self.assertLess(abs(tot_r_cpg - tot_r_nai), 1e-11)
        self.assertLess(abs(tot_r_cpg - tot_r_uni), 1e-11)
        self.assertLess(abs(tot_r_cpg - tot_r_rd), 1e-11)

        tot_c_cpg = sum(tr.step_cost for tr in c_cpg.transitions)
        tot_c_nai = sum(tr.step_cost for tr in c_nai.transitions)
        tot_c_uni = sum(tr.step_cost for tr in c_uni.transitions)
        tot_c_rd = sum(tr.step_cost for tr in c_rd.transitions) + sum(red_c)
        self.assertLess(abs(tot_c_cpg - tot_c_nai), 1e-11)
        self.assertLess(abs(tot_c_cpg - tot_c_uni), 1e-11)
        self.assertLess(abs(tot_c_cpg - tot_c_rd), 1e-11)

    def test_03_rd_mlp_and_linear_ppo_gradients_match_finite_diff(self) -> None:
        # 1. RD MLP finite-difference gradient check
        psi = [0.2 * keyed_normal("ut_fd_rd", 0, d) for d in range(num_rd_params())]
        feat = [0.3 * keyed_normal("ut_fd_rdf", 0, i) for i in range(RD_IN)]
        hid, raw_c, _ = rd_mlp_forward(psi, feat)
        g = [0.0] * len(psi)
        rd_mlp_backward_add(psi, feat, hid, raw_c, 1.37, g)
        eps = 1e-6
        for idx in (0, 17, 144, 156, 168):
            p_plus = list(psi)
            p_minus = list(psi)
            p_plus[idx] += eps
            p_minus[idx] -= eps
            fd = 1.37 * (rd_mlp_forward(p_plus, feat)[2] - rd_mlp_forward(p_minus, feat)[2]) / (2.0 * eps)
            self.assertLess(abs(g[idx] - fd), 1e-5, f"RD grad mismatch at {idx}: {g[idx]} vs {fd}")

        # 2. Linear actor fused PPO finite-difference gradient check
        w = [0.15 * keyed_normal("ut_fd_lin", 0, d) for d in range(LIN_IDX_DIM)]
        elig_feats = [[0.25 * keyed_normal("ut_fd_lf", u, i) for i in range(18)] for u in range(3)]
        opts = [
            (0, 0, 1.0, 0.25, 0.8),
            (1, 0, 0.75, 0.40, 0.0),
            (2, 1, 1.0, 0.30, 0.5),
        ]
        temp, adv_n, ent_c, v_max = 0.30, 0.85, 0.01, 4.0

        def _eval_obj(wv):
            prb_w = 0.08 * _softplus(wv[LIN_IDX_PRB_OFF])
            w_vq = _softplus(wv[LIN_IDX_VQ_OFF])
            dls = [linear_actor_forward_ue(wv, f) for f in elig_feats]
            logits = []
            for u_i, pos, sc_f, wn, qg in opts:
                sc = (v_max * math.tanh(dls[u_i][pos] / v_max)) * sc_f - prb_w * wn + w_vq * qg
                logits.append(sc / temp)
            logits.append(0.0)
            probs = _softmax(logits)
            lp = math.log(max(1e-12, probs[0]))
            ent = -sum(p * math.log(max(1e-12, p)) for p in probs)
            return lp, ent

        lp0, _ = _eval_obj(w)
        pk = _BU4PickStep(options=opts, chosen_idx=0, old_log_prob=lp0 - 0.05)
        g_a = [0.0] * LIN_IDX_DIM
        kl, n_p = linear_actor_fused_ppo_step(w, elig_feats, [pk], temp, adv_n, 0.20, 1.0, ent_c, g_a, v_max=v_max)
        self.assertEqual(n_p, 1)
        self.assertGreaterEqual(kl, 0.0)

        def _ppo_loss(wv):
            lp, ent = _eval_obj(wv)
            ratio = math.exp(lp - pk.old_log_prob)
            return ratio * adv_n + ent_c * ent

        for idx in (0, 5, 18, 19, 37, LIN_IDX_PRB_OFF, LIN_IDX_VQ_OFF):
            wp, wm = list(w), list(w)
            wp[idx] += eps
            wm[idx] -= eps
            fd = (_ppo_loss(wp) - _ppo_loss(wm)) / (2.0 * eps)
            self.assertLess(abs(g_a[idx] - fd), 1e-5, f"Linear PPO grad mismatch at {idx}: {g_a[idx]} vs {fd}")

    def test_04_linear_and_hybrid_counterfactual_bit_exact_parity(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        seed_cfg = SeedSplitConfig()
        w_lin = [0.1 * keyed_normal("ut_lin_p", 0, d) for d in range(LIN_IDX_DIM)]
        p_lin = LinearIndexOARCPolicy(w_lin, "lin", C7_OARC_DYNV_R5_CFG)
        p_lin_cf = LinearCounterfactualAuditPolicy(w_lin, "lin_cf", C7_OARC_DYNV_R5_CFG)
        r_a = run_episode("train", 9, cfg, p_lin, seed_cfg, False)
        r_b = run_episode("train", 9, cfg, p_lin_cf, seed_cfg, False)
        self.assertAlmostEqual(r_a.class_timely_rate["async_event"], r_b.class_timely_rate["async_event"], places=12)
        self.assertGreater(p_lin_cf.stats["non_empty_batches"], 50.0)

        p_st = [0.2, 0.8, 0.4, 0.2, 1.0, 1.0, 0.4, 0.8, -1.0, -0.1]
        r_st = run_episode("train", 9, cfg, HybridCGStrictTunedEDFPolicy(p_st), seed_cfg, False)
        self.assertGreater(r_st.class_timely_rate["async_event"], 0.30)

        p_sl = p_st + [-0.5, -0.5, 0.5, 1.4]
        self.assertEqual(len(p_st), HYBRID_STRICT_DIM)
        self.assertEqual(len(p_sl), HYBRID_SLACK_DIM)
        p_h = HybridCGSlackAwareTunedEDFPolicy(p_sl, "hyb", C7_OARC_DYNV_R5_CFG)
        p_h_cf = HybridSlackCounterfactualAuditPolicy(p_sl, "hyb_cf", C7_OARC_DYNV_R5_CFG)
        r_ha = run_episode("train", 9, cfg, p_h, seed_cfg, False)
        r_hb = run_episode("train", 9, cfg, p_h_cf, seed_cfg, False)
        self.assertAlmostEqual(r_ha.class_timely_rate["async_event"], r_hb.class_timely_rate["async_event"], places=12)
        self.assertGreater(p_h_cf.stats["non_empty_batches"], 50.0)

    def test_05_cpg_v2_zero_stale_cross_cycle_and_exact_conservation(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        seed_cfg = SeedSplitConfig()
        th = [0.08 * keyed_normal("ut_p1_cons", 0, d) for d in range(num_hlg_policy_params())]
        th[222], th[223], th[224] = -0.5, 0.0, 1.55

        for ep in (3, 7, 11):
            c_v2 = CycleScopedCPGCollector(th, 0.30, "ut_v2_roll", ep, use_vq=True)
            c_nai = DelayedCreditCMDPCollector(th, 0.30, "ut_v2_roll", ep, credit_mode="naive", use_vq=True)
            r_a = run_episode("train", ep, cfg, c_v2, seed_cfg, False)
            r_b = run_episode("train", ep, cfg, c_nai, seed_cfg, False)
            self.assertAlmostEqual(r_a.class_timely_rate["async_event"], r_b.class_timely_rate["async_event"], places=12)
            c_nai.flush_residual_credit()
            if c_v2.transitions:
                c_v2.transitions[-1].step_reward += c_v2._unattributed_async_rew
            tot_r_v2 = sum(tr.step_reward for tr in c_v2.transitions)
            tot_r_nai = sum(tr.step_reward for tr in c_nai.transitions)
            tot_c_v2 = sum(tr.step_cost for tr in c_v2.transitions)
            tot_c_nai = sum(tr.step_cost for tr in c_nai.transitions)
            self.assertLess(abs(tot_r_v2 - tot_r_nai), 1e-11)
            self.assertLess(abs(tot_c_v2 - tot_c_nai), 1e-11)
            self.assertLessEqual(c_v2.max_attr_lag, 7)


if __name__ == "__main__":
    unittest.main()
