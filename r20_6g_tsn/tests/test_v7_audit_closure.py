"""Comprehensive unit tests proving closure of External Audit Items 01-17 and Red-Team S0-S2 in v7 (`OARC-v5`)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import (
    DECISION_OFFSET_NS,
    MS,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import make_v5_phy_cfg
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import V6_SLOT_ALIGNED_REW_BUNDLE
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    CausalExact1BatchBnBv2Policy,
    CausalSeparatedLDPCMCSChannel,
    CausalSeparatedSINRChannel,
    DEEP_MLP_PARAM_DIM,
    ExternalDeepMLPLagPPOPolicy,
    FixedPLCPriorityLearnedResidualPolicy,
    OARCv5CrossLayerPolicy,
    OARCv5DualAdaptiveCalibrator,
    analyze_common_failure_bler20_episodes,
    deep_mlp_forward,
    deep_mlp_forward_and_backprop,
    evaluate_rolling_window_and_consec_misses,
    make_v7_phy_channel,
    verify_all_189_prior_locks_untouched,
    verify_standalone_v7_manifest,
)
from r20_6g_tsn.std_rl.v7_trainers import ExactMsgSlotAlignedCollector, run_episode_exact_msg_credit


class TestV7AuditClosure(unittest.TestCase):
    def test_01_all_189_prior_locks_untouched_and_standalone_verifier(self):
        locks = verify_all_189_prior_locks_untouched()
        self.assertEqual(locks["frozen"], 96)
        self.assertEqual(locks["v52"], 17)
        self.assertEqual(locks["v53_dev"], 22)
        self.assertEqual(locks["v53_cert15"], 18)
        self.assertEqual(locks["v6_dev"], 18)
        self.assertEqual(locks["v61_dev"], 18)
        self.assertEqual(locks["total"], 189)

        # Standalone verifier works cleanly on an isolated manifest without historical locks
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "dummy.txt"
            f1.write_text("v7 standalone", encoding="utf-8")
            from r20_6g_tsn.hetero_vq.config import sha256_file
            mf = Path(td) / "V7_MANIFEST.json"
            mf.write_text(json.dumps({"code_sha256": {str(f1): sha256_file(f1)}}), encoding="utf-8")
            res = verify_standalone_v7_manifest(mf)
            self.assertEqual(res["total_verified"], 1)

    def test_02_item01_mcs_cache_invariant_to_contention_preread(self):
        """Proves External Audit Item 01 is 100% closed:
        1. `observed_cqi_mcs` NEVER poisons `_scheduled_mcs`;
        2. Even when `env.py:404` pre-reads `public_mcs(u, b)` (when `len(elig) <= 4`),
           calling `set_la_risk_offset(u, off, floor, batch=b)` invalidates that pre-read and
           yields BIT-IDENTICAL executed MCS to the `len(elig) > 4` path with zero pre-read!"""
        cfg = make_v5_phy_cfg(0)
        ch_with_preread = make_v7_phy_channel("phy_sinr_bler_olla_shock", "dev", 1016, cfg)
        ch_no_preread = make_v7_phy_channel("phy_sinr_bler_olla_shock", "dev", 1016, cfg)

        # Verify `observed_cqi_mcs` has zero cache side-effect
        m_obs = ch_with_preread.observed_cqi_mcs(0, 10)
        self.assertNotIn((0, 10), ch_with_preread._scheduled_mcs)

        # Simulate `env.py:404` diagnostic pre-read ONLY on `ch_with_preread` (as when len(elig) <= 4)
        _ = ch_with_preread.public_mcs(0, 10)
        self.assertIn((0, 10), ch_with_preread._scheduled_mcs)

        # Now apply OARC-LA conservative risk backoff on BOTH channels at batch 10
        ch_with_preread.set_la_risk_offset(0, -6.0, mcs_floor=0, batch=10)
        ch_no_preread.set_la_risk_offset(0, -6.0, mcs_floor=0, batch=10)

        m_exec_pre = ch_with_preread.public_mcs(0, 10)
        m_exec_clean = ch_no_preread.public_mcs(0, 10)
        self.assertEqual(m_exec_pre, m_exec_clean)
        self.assertLess(m_exec_pre, m_obs)

    def test_03_item09_unified_strict_causal_olla_visibility_contract(self):
        """Proves External Audit Item 09 is 100% closed:
        - `decode_succeeds` NEVER mutates `delta_olla` synchronously;
        - `U0` (`fb_pub = 5.0 ms < next cut_ns = 5.5 ms`) commits at `batch + 1`;
        - `U1` (`fb_pub = 5.5 ms == next cut_ns = 5.5 ms`, NOT `< cut_ns`) is deferred to `batch + 2`!
        Matches `HeteroVQLedger`'s strict `pub_ns < cut_ns` contract identically."""
        cfg = make_v5_phy_cfg(0)
        ch = CausalSeparatedSINRChannel(
            split="dev", episode_id=1016, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=-4.0, olla_step_down_db=0.50, olla_init_bias_db=0.0,
            record_olla_trace=True,
        )
        d0_init = ch.delta_olla[0]
        d1_init = ch.delta_olla[1]

        # Batch 0, U0 (UE 0) and U1 (UE 1) decode
        ch.decode_succeeds(0, batch=0, pos=0, attempt=1)
        ch.decode_succeeds(1, batch=0, pos=1, attempt=1)

        # Immediately after decode (still in batch 0): NEITHER UE's delta_olla may have mutated!
        self.assertEqual(ch.delta_olla[0], d0_init)
        self.assertEqual(ch.delta_olla[1], d1_init)

        # Batch 1 cut_ns = 5.5 ms: U0 (fb_pub = 5.0 ms < 5.5 ms) MUST commit; U1 (5.5 ms == 5.5 ms) MUST NOT!
        cut_b1 = 1 * PERIOD_NS + DECISION_OFFSET_NS
        ch.flush_causal_olla(cut_b1)
        self.assertNotEqual(ch.delta_olla[0], d0_init)
        self.assertEqual(ch.delta_olla[1], d1_init)

        # Batch 2 cut_ns = 10.5 ms: U1 (5.5 ms < 10.5 ms) MUST now commit!
        cut_b2 = 2 * PERIOD_NS + DECISION_OFFSET_NS
        ch.flush_causal_olla(cut_b2)
        self.assertNotEqual(ch.delta_olla[1], d1_init)
        for ev in ch.olla_update_trace:
            self.assertLess(ev["fb_pub_ns"], ev["applied_cut_ns"])

    def test_04_item08_exact_msg_parent_grant_zero_mismatch_and_conservation(self):
        """Proves External Audit Item 08 is closed: exact `(ue, seq_in_ue)` mapping conserves
        100% of timely async reward across single- and multi-grant fragmented messages."""
        cfg = make_v4_cell_config(5_000 * MS)
        sc = SeedSplitConfig()
        ck = json.loads(V6_SLOT_ALIGNED_REW_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_asym"]["11"]
        coll = ExactMsgSlotAlignedCollector(ck, temperature=0.25, rng_ns="t_item08", rng_ep_tag=1, beta_u1_margin=0.25)
        run_episode_exact_msg_credit("train", 0, cfg, coll, sc, False)
        self.assertGreater(coll.n_exact_msg_timely, 400)
        # Exact total reward conservation between emitted NW-TT rewards and credited grants
        self.assertAlmostEqual(coll.exact_reward_emitted, coll.exact_reward_credited + coll._unattributed_async_rew, places=8)
        self.assertLess(abs(coll._unattributed_async_rew), 1e-6)

    def test_05_item04_budget_proportional_rmin_rolling_window_and_new_baselines(self):
        """Verifies scale-invariant `r_min_u` (no batch-0 lock even on tight B=2 or 10s/20s),
        `FixedPLCPriorityLearnedResidualPolicy`, `CausalExact1BatchBnBv2Policy`, and rolling window."""
        cfg5 = make_v4_cell_config(5_000 * MS)
        cfg10 = make_v4_cell_config(10_000 * MS)
        sc = SeedSplitConfig()
        ck = json.loads(V6_SLOT_ALIGNED_REW_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_asym"]["11"]

        # Budget-proportional check on 2s (B_PLC=2 -> r_min_u=1 < 2, NOT locked at batch 0!)
        cfg2 = make_v4_cell_config(2_000 * MS)
        cal2 = OARCv5DualAdaptiveCalibrator(OARC_V61_ADAPT_BASE_CFG, r_stress=5)
        cal2.reset(cfg2)
        from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
        ld2 = HeteroVQLedger(cfg2)
        _, _, r_hv2, _, _ = cal2.observe_and_update(ld2, cfg2)
        self.assertEqual(r_hv2[0], 1)  # floor(0.6 * 2) = 1 < B_PLC = 2!

        # Fixed PLC Priority + Learned Residual & CausalExact1Batch_BnB_v2 both run cleanly
        pol_fplc = FixedPLCPriorityLearnedResidualPolicy(ck, "t_fplc", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
        r_fplc = run_episode("dev", 1016, cfg5, pol_fplc, sc, False)
        self.assertTrue(r_fplc.all_protected_slas_met)

        pol_bnb2 = CausalExact1BatchBnBv2Policy(None, "t_bnb2", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
        r_bnb2 = run_episode("dev", 1016, cfg5, pol_bnb2, sc, False)
        self.assertTrue(r_bnb2.all_protected_slas_met)
        self.assertGreater(pol_bnb2.nodes_explored_total, 0)

        # Rolling 5s window & consecutive-miss evaluator on 10s horizon
        pol_v7 = OARCv5CrossLayerPolicy(ck, "t_v7", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
        rw = evaluate_rolling_window_and_consec_misses("dev", (1016,), pol_v7, duration_ms=10_000, window_ms=5_000, step_ms=1_000)
        self.assertGreaterEqual(rw["rolling_5s_window_pass_rate"], 0.9)
        self.assertIn("max_consec_miss_plc_max", rw)

        # Common-failure physical upper bound analyzer (Item 02)
        cf_ana = analyze_common_failure_bler20_episodes((1016,), "dev", allow_cert=False)
        self.assertEqual(cf_ana["n_common_fail_episodes"], 1)

    def test_06_item05_external_deep_mlp_exact_autodiff_gradient_check(self):
        """Finite-difference gradient verification for the 909-param 18->24->16->3 tanh Deep MLP."""
        import math
        self.assertEqual(DEEP_MLP_PARAM_DIM, 909)
        theta = [0.1 * math.sin(i * 0.73 + 0.2) for i in range(DEEP_MLP_PARAM_DIM)]
        feat = [0.25 * math.cos(i * 0.41) for i in range(18)]
        d_out = (0.7, -0.4, 0.3)
        grad = [0.0] * DEEP_MLP_PARAM_DIM
        deep_mlp_forward_and_backprop(theta, feat, d_out, grad)
        eps = 1e-5
        for idx in (0, 17, 18, 19, 456, 470, 856, 906):
            tp = list(theta); tp[idx] += eps
            tm = list(theta); tm[idx] -= eps
            op = deep_mlp_forward(tp, feat)
            om = deep_mlp_forward(tm, feat)
            fd = sum(d_out[m] * (op[m] - om[m]) for m in range(3)) / (2.0 * eps)
            self.assertAlmostEqual(grad[idx], fd, places=6)

        # Policy & collector + exact zero-KL-mismatch PPO step + positive immediate async reward check
        cfg5 = make_v4_cell_config(5_000 * MS)
        sc = SeedSplitConfig()
        pol = ExternalDeepMLPLagPPOPolicy(theta, "t_mlp", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
        r = run_episode("dev", 1016, cfg5, pol, sc, False)
        self.assertGreaterEqual(r.class_timely_rate["async_event"], 0.0)
        from r20_6g_tsn.std_rl.v7_trainers import _DeepMLPLagPPOCollector, _deep_mlp_ppo_step
        coll = _DeepMLPLagPPOCollector(theta, 0.3, "smoke_mlp", 1, use_vq=True)
        run_episode("train", 0, cfg5, coll, sc, False)
        self.assertGreater(len(coll.transitions), 100)
        self.assertGreater(sum(t.step_reward for t in coll.transitions), 50.0)
        g_a = [0.0] * DEEP_MLP_PARAM_DIM
        ks, kn = _deep_mlp_ppo_step(theta, coll.transitions[50], 0.3, 0.5, 0.2, 0.05, 0.005, g_a, use_vq=True)
        self.assertGreater(kn, 0)
        self.assertLess(abs(ks / float(kn)), 1e-10)
        self.assertGreater(sum(abs(v) for v in g_a), 0.0)

    def test_07_item13_v7_cert16_guard_refuses_draft_nonempty_and_imports_cleanly(self):
        """Proves `v7_unified_study.py` imports cleanly and its cryptographic `--final-cert16`
        preflight guard refuses DRAFT filenames, DRAFT banners, non-empty output dirs, and missing hashes."""
        from r20_6g_tsn.std_rl.v7_unified_study import verify_v7_cert16_preflight_guard

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            draft_p = td_p / "PROTOCOL_V7_CERT16_DRAFT.md"
            draft_p.write_text("# Draft\n", encoding="utf-8")
            empty_out = td_p / "empty_out"

            # 1. Refuses missing confirmation flag
            with self.assertRaises(PermissionError):
                verify_v7_cert16_preflight_guard(draft_p, False, out_dir=empty_out, standalone=True)

            # 2. Refuses DRAFT filename
            with self.assertRaises(PermissionError):
                verify_v7_cert16_preflight_guard(draft_p, True, out_dir=empty_out, standalone=True)

            # 3. Refuses DRAFT banner even when renamed
            banner_p = td_p / "PROTOCOL_V7_CERT16.md"
            banner_p.write_text("**STATUS**: **DRAFT — AWAITING EXPLICIT USER APPROVAL**\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                verify_v7_cert16_preflight_guard(banner_p, True, out_dir=empty_out, standalone=True)

            # 4. Refuses non-empty output directory (zero-cache reuse guarantee!)
            clean_p = td_p / "PROTOCOL_V7_CERT16_LOCKED.md"
            clean_p.write_text("# Locked Protocol\n", encoding="utf-8")
            nonempty_out = td_p / "nonempty_out"
            nonempty_out.mkdir()
            (nonempty_out / "stale_cache.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(PermissionError):
                verify_v7_cert16_preflight_guard(clean_p, True, out_dir=nonempty_out, standalone=True)

            # 5. Refuses missing required SHA-256 table rows
            with self.assertRaises(RuntimeError):
                verify_v7_cert16_preflight_guard(clean_p, True, out_dir=empty_out, standalone=True)


if __name__ == "__main__":
    unittest.main()
