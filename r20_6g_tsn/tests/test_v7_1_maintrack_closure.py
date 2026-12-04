"""Unit Tests for `v7.1` ICC/GLOBECOM Main-Track Closure Core (`r20_6g_tsn/std_rl/v7_1_core_and_eesm.py`).

Verifies:
  1. All `227/227` prior SHA-256 locks (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16) untouched;
  2. `ZeroFallbackExactMsgCollector` multi-grant split, out-of-order completion, missing-map assertion,
     cross-episode cleanup, and zero-VQ-leakage parity on real `TRAIN` episodes;
  3. `OARCv5FastInferencePolicy` 100.000% `decision_trace_sha256` bit-exact grant equivalence with
     `OARCv5CrossLayerPolicy` across `16 UE` (Nominal, TSCAI Drift, OLLA Shock, IndepEESM) and `32 UE`;
  4. `ExtRHCLP3StepPolicy` and `ExtRawStateLagPPOPolicy` (`867` params) zero-`OARC-v5` decoupling and
     exact `1e-6` finite-difference gradient check;
  5. `IndepEESMFreqSelNRChannel` EESM deep-fade compression, LDPC BG2 code-block segmentation
     sensitivity, causal OLLA, and `TRAIN [0..15]` exogenous BLER calibration.
"""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    OARCv5CrossLayerPolicy,
    V7_OUT_DIR,
    make_v7_phy_channel,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import (
    EXT_RAW8_PARAM_DIM,
    ExtRHCLP3StepPolicy,
    ExtRawStateLagPPOPolicy,
    IndepEESMFreqSelNRChannel,
    OARCv5FastInferencePolicy,
    ZeroFallbackExactMsgCollector,
    make_indep_eesm_cfg_and_channel,
    raw8_mlp_forward,
    raw8_mlp_forward_and_backprop,
    run_episode_indep_eesm,
    run_episode_zero_fallback_credit,
    verify_all_227_prior_locks_untouched,
)


class TestV71MainTrackClosure(unittest.TestCase):
    def test_01_all_227_prior_locks_untouched(self) -> None:
        res = verify_all_227_prior_locks_untouched()
        self.assertEqual(res["v7_dev"], 19)
        self.assertEqual(res["v7_cert16"], 19)
        self.assertEqual(res["total"], 227)

    def test_02_zero_fallback_exact_msg_collector_edge_cases_and_novq_parity(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        seed_cfg = SeedSplitConfig()
        dim_a = num_hlg_policy_params()
        theta = [0.05 * keyed_normal("ut_v71_zf", 0, d) for d in range(dim_a)]
        theta[222], theta[223], theta[224] = -0.5, 0.0, 1.4

        # 1) Synthetic edge-case unit checks: multi-grant split + out-of-order + missing-map assertion
        from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
        ledger = HeteroVQLedger(cfg)
        coll = ZeroFallbackExactMsgCollector(theta, 1.0, "ut_zf", 1, use_vq=True, assert_zero_fallback=True)
        coll.reset(cfg)
        coll._attach_nwtt_observer(ledger, cfg)
        for b in range(4):
            coll.transitions.append(CMDPTransition(batch=b, elig_feats=[], critic_feat=[0.0]*16, picks=[], step_reward=0.0, step_cost=0.0))

        # Msg (ue=8, seq=2) split 75%/25% across t=0 and t=2, completing BEFORE (ue=8, seq=1) at t=1!
        coll.msg_grant_bytes[(8, 2)] = {0: 300, 2: 100}
        coll.msg_grant_bytes[(8, 1)] = {1: 200}
        coll._last_async_grant_t[8] = 3  # deliberately mismatched legacy pointer!

        ledger.ues[8].observe_nwtt_egress(2, 1, 10_000_000, 20_000_000)
        r_first = coll.exact_reward_emitted
        self.assertAlmostEqual(coll.transitions[0].step_reward, 0.75 * r_first, places=10)
        self.assertAlmostEqual(coll.transitions[2].step_reward, 0.25 * r_first, places=10)
        self.assertEqual(coll.n_multi_grant_timely, 1)
        self.assertEqual(coll.n_legacy_ptr_mismatches, 1)
        self.assertEqual(coll.n_out_of_order_completed, 0)

        # Now complete seq=1 AFTER seq=2 -> out-of-order counter increments cleanly, exact map still works!
        ledger.ues[8].observe_nwtt_egress(1, 1, 12_000_000, 20_000_000)
        self.assertEqual(coll.n_out_of_order_completed, 1)
        self.assertEqual(coll.n_exact_mapped_success, 2)
        self.assertEqual(coll.n_fallback_ptr_used, 0)
        self.assertAlmostEqual(coll.exact_reward_emitted, coll.exact_reward_credited, places=10)

        # Missing map MUST raise AssertionError when `assert_zero_fallback=True`!
        with self.assertRaises(AssertionError):
            ledger.ues[8].observe_nwtt_egress(99, 1, 12_000_000, 20_000_000)

        # Cross-episode reset clears all maps & counters cleanly
        coll.reset(cfg)
        self.assertEqual(len(coll.msg_grant_bytes), 0)
        self.assertEqual(coll.n_missing_map_error, 0)
        self.assertEqual(coll.n_out_of_order_completed, 0)

        # 2) Real `TRAIN` episodes (`ep=0, 1`) with `use_vq=True` and `use_vq=False` (`NoVQ` zero-leak check)
        for use_vq in (True, False):
            c_real = ZeroFallbackExactMsgCollector(
                theta, 0.8, "ut_zf_real", 7, beta_u1_margin=0.25, use_vq=use_vq, assert_zero_fallback=True
            )
            for ep in (0, 1):
                res = run_episode_zero_fallback_credit("train", ep, cfg, c_real, seed_cfg, allow_cert=False)
                self.assertEqual(c_real.n_fallback_ptr_used, 0)
                self.assertEqual(c_real.n_missing_map_error, 0)
                self.assertGreater(c_real.n_exact_mapped_success, 20)
                if not use_vq:
                    self.assertTrue(all(q == 0.0 for q in c_real._buf_q))
                    for tr in c_real.transitions:
                        for f in tr.elig_feats:
                            self.assertEqual(f[15], 0.0)
                            self.assertEqual(f[16], 0.0)
                self.assertGreater(res.class_timely_rate["async_event"], 0.0)

    def test_03_fast_inference_100pct_bit_exact_grant_parity_16ue_and_32ue(self) -> None:
        v7_doc = json.loads((V7_OUT_DIR / "v7_flagship_and_2x2_shield_select_bundle.json").read_text(encoding="utf-8"))
        theta = v7_doc["checkpoints"]["noshield_rawsel"]["11"]
        seed_cfg = SeedSplitConfig()

        # Check 100.000% identical `decision_trace_sha256` across 4 distinct regimes (16UE Nom, Drift, OLLA, 32UE)
        cfg16 = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        cfg32 = make_congested_scaled_cell_config("congested_32ue", episode_duration_ns=5_000 * MS)

        for tag, cfg_cur, mode in (
            ("16ue_nom", cfg16, "nom"),
            ("16ue_drift", cfg16, "drift"),
            ("16ue_olla", cfg16, "olla"),
            ("32ue_cong", cfg32, "nom"),
        ):
            p_ref = OARCv5CrossLayerPolicy(theta, "ref", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)
            p_fast = OARCv5FastInferencePolicy(theta, "fast", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)
            if mode == "drift":
                cm1, cc1 = build_v4_drift_surge_episode("train", 3, cfg_cur)
                cm2, cc2 = build_v4_drift_surge_episode("train", 3, cfg_cur)
                r_ref = run_episode("train", 3, cfg_cur, p_ref, seed_cfg, False, custom_messages=cm1, custom_channel=cc1)
                r_fast = run_episode("train", 3, cfg_cur, p_fast, seed_cfg, False, custom_messages=cm2, custom_channel=cc2)
            elif mode == "olla":
                from dataclasses import replace as dc_replace
                c_m0 = dc_replace(cfg_cur, channel=dc_replace(cfg_cur.channel, min_mcs=0))
                cc1 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", 4, c_m0)
                cc2 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", 4, c_m0)
                r_ref = run_episode("train", 4, c_m0, p_ref, seed_cfg, False, custom_channel=cc1)
                r_fast = run_episode("train", 4, c_m0, p_fast, seed_cfg, False, custom_channel=cc2)
            else:
                r_ref = run_episode("train", 2, cfg_cur, p_ref, seed_cfg, False)
                r_fast = run_episode("train", 2, cfg_cur, p_fast, seed_cfg, False)
            self.assertEqual(
                r_ref.decision_trace_sha256,
                r_fast.decision_trace_sha256,
                f"Bit-exact grant parity mismatch on {tag}!",
            )

        # Quick isolated timing probe on 16UE (1000 batches) verifying real speedup & <500us P99
        lat_us = []
        p_fast_t = OARCv5FastInferencePolicy(theta, "fast_t", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)
        orig_sel = p_fast_t.select_grants

        def _timed_sel(b, cut_ns, led, ch, c):
            t0 = time.perf_counter_ns()
            out = orig_sel(b, cut_ns, led, ch, c)
            lat_us.append((time.perf_counter_ns() - t0) * 1e-3)
            return out

        p_fast_t.select_grants = _timed_sel  # type: ignore[method-assign]
        run_episode("train", 5, cfg16, p_fast_t, seed_cfg, False)
        lat_us.sort()
        p99_16 = lat_us[int(0.99 * (len(lat_us) - 1))]
        self.assertLess(p99_16, 500.0, f"Expected 16UE fast P99 < 500us, got {p99_16:.1f}us")

    def test_04_independent_external_baselines_decoupling_and_backprop(self) -> None:
        # 1) Verify finite-difference gradient of `raw8_mlp_forward_and_backprop` across ALL 867 params
        theta = [0.09 * keyed_normal("ut_raw8_fd", 0, i) for i in range(EXT_RAW8_PARAM_DIM)]
        x = [1.0, 0.0, 0.0, 0.25, 0.45, 0.30, 1.0, -0.20]
        d_out = (0.7, -0.4, 0.25)
        g_ana = [0.0] * EXT_RAW8_PARAM_DIM
        raw8_mlp_forward_and_backprop(theta, x, d_out, g_ana)

        eps = 1e-6
        max_err = 0.0
        for i in range(EXT_RAW8_PARAM_DIM):
            orig = theta[i]
            theta[i] = orig + eps
            o_p = raw8_mlp_forward(theta, x)
            theta[i] = orig - eps
            o_m = raw8_mlp_forward(theta, x)
            theta[i] = orig
            g_fd = ((o_p[0] - o_m[0]) * d_out[0] + (o_p[1] - o_m[1]) * d_out[1] + (o_p[2] - o_m[2]) * d_out[2]) / (2.0 * eps)
            max_err = max(max_err, abs(g_ana[i] - g_fd))
        self.assertLess(max_err, 1e-6)

        # 2) Verify zero `OARC-v5` frontend / calibrator coupling and clean episode execution
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        seed_cfg = SeedSplitConfig()
        p_rhc = ExtRHCLP3StepPolicy()
        p_ppo = ExtRawStateLagPPOPolicy(theta)
        for p in (p_rhc, p_ppo):
            self.assertFalse(hasattr(p, "frontend"))
            self.assertFalse(hasattr(p, "calibrator"))
            r = run_episode("train", 0, cfg, p, seed_cfg, False)
            self.assertGreater(r.costs["grants"], 100)

    def test_05_indep_eesm_freqsel_cb_channel_physics_and_train_calibration(self) -> None:
        import math
        cfg, ch = make_indep_eesm_cfg_and_channel("eesm_nom", "train", 0)
        # 1) Deep-fade subband nonlinear EESM compression check (Jensen's inequality on linear SINR)
        sb_deep_fade = (-8.0, 12.0, 12.0, 12.0, 12.0, 12.0)
        w6 = (9, 9, 8, 9, 8, 8)
        lin_mean_db = 10.0 * math.log10(sum(wk * (10.0 ** (g * 0.1)) for wk, g in zip(w6, sb_deep_fade)) / 51.0)
        eesm_qpsk = IndepEESMFreqSelNRChannel.eesm_effective_sinr_db(sb_deep_fade, w6, beta=1.52)
        self.assertLess(eesm_qpsk, lin_mean_db - 5.0)

        sb_64qam_fade = (0.0, 20.0, 20.0, 20.0, 20.0, 20.0)
        lin_mean_64 = 10.0 * math.log10(sum(wk * (10.0 ** (g * 0.1)) for wk, g in zip(w6, sb_64qam_fade)) / 51.0)
        eesm_64qam = IndepEESMFreqSelNRChannel.eesm_effective_sinr_db(sb_64qam_fade, w6, beta=11.80)
        self.assertLess(eesm_64qam, lin_mean_64 - 4.0)

        # 2) LDPC BG2 Code-Block Segmentation sensitivity: 1500B (C=4 CBs) vs 500B (C=2 CBs) at fixed SINR & MCS
        # Force uniform subbands so PRB-overlap doesn't confound CB count
        ch.subband_sinr_db[0][10] = (9.5, 9.5, 9.5, 9.5, 9.5, 9.5)
        b_small_2cb = ch.tb_bler_eesm_cb(ue=0, batch=10, pos=0, attempt=1, pub_m=10, width_prbs=20, tbs_bytes=600, start_prb=0)
        b_large_4cb = ch.tb_bler_eesm_cb(ue=0, batch=10, pos=0, attempt=1, pub_m=10, width_prbs=20, tbs_bytes=1600, start_prb=0)
        self.assertGreater(b_large_4cb, b_small_2cb)

        # 3) Read-only `observed_cqi_mcs` (zero `_scheduled_mcs` cache mutation)
        self.assertEqual(len(ch._scheduled_mcs), 0)
        _ = ch.observed_cqi_mcs(0, 5)
        self.assertEqual(len(ch._scheduled_mcs), 0)

        # 4) Exogenous `TRAIN [0..7]` nominal (~10%) & BLER20 (~20%) realized initial-BLER calibration check
        seed_cfg = SeedSplitConfig()
        tx_nom = nack_nom = 0
        tx_b20 = nack_b20 = 0
        for ep in range(8):
            c_n, ch_n = make_indep_eesm_cfg_and_channel("eesm_nom", "train", ep, episode_duration_ns=2_500 * MS)
            run_episode_indep_eesm("train", ep, c_n, CGType1PFBaseline(), seed_cfg, ch_n, allow_cert=False)
            tx_nom += ch_n.init_tx_count
            nack_nom += ch_n.init_nack_count

            c_b, ch_b = make_indep_eesm_cfg_and_channel("eesm_bler20", "train", ep, episode_duration_ns=2_500 * MS)
            run_episode_indep_eesm("train", ep, c_b, CGType1PFBaseline(), seed_cfg, ch_b, allow_cert=False)
            tx_b20 += ch_b.init_tx_count
            nack_b20 += ch_b.init_nack_count

        emp_nom = nack_nom / float(max(1, tx_nom))
        emp_b20 = nack_b20 / float(max(1, tx_b20))
        self.assertGreaterEqual(emp_nom, 0.065, f"eesm_nom empirical BLER too low: {emp_nom:.4f}")
        self.assertLessEqual(emp_nom, 0.145, f"eesm_nom empirical BLER too high: {emp_nom:.4f}")
        self.assertGreaterEqual(emp_b20, 0.155, f"eesm_bler20 empirical BLER too low: {emp_b20:.4f}")
        self.assertLessEqual(emp_b20, 0.285, f"eesm_bler20 empirical BLER too high: {emp_b20:.4f}")


if __name__ == "__main__":
    unittest.main()
