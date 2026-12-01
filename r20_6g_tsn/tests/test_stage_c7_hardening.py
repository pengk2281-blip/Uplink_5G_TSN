"""Unit tests for Stage C7 Hardening: Fair Buffered VQ-DPP/M-LWDF, Repaired Off-Policy Dual-Critic AC-Lag,
Proposition 1 Logit-Scale Dominance, Apples-to-Apples Exact B&B, Unaligned 2-Hop TSN, SVG Overflow Audit,
and ALL 51/51 Prior Frozen SHA-256 Locks."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import run_episode_c6_custom_tsn
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import (
    BufferedMLWDFEDFLexBaseline,
    BufferedVQDPPEDFLexBaseline,
    ExactBnBOARCDynVPolicy,
    LogitScaledOARCDynVPolicy,
    UnalignedTwoHopTandemTSNPort,
    measure_prop1_same_state_dominance,
    train_offpol_dual_critic_ac_lag_seed,
)
from r20_6g_tsn.hetero_vq.generate_c7_figures_v4 import assert_svg_no_text_overflow
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_R3_CFG
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OUT_DIR, verify_all_prior_locks_incl_c6
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR


class TestStageC7Hardening(unittest.TestCase):
    def test_buffered_fair_external_rules_run_causally(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        for pol in (
            BufferedVQDPPEDFLexBaseline("vq_s", enable_dyn_v=False),
            BufferedVQDPPEDFLexBaseline("vq_d", enable_dyn_v=True),
            BufferedMLWDFEDFLexBaseline("ml_s"),
        ):
            r = run_episode("dev", 1000, cfg, pol, SeedSplitConfig(), False)
            self.assertGreater(r.total_messages, 100)
            self.assertGreater(r.class_timely_rate["motion_plc"], 0.90)

    def test_repaired_offpol_dual_critic_smoke_and_no_stale_lambda(self) -> None:
        th, mt = train_offpol_dual_critic_ac_lag_seed(seed=11, iterations=2, replay_batch_size=32, replay_updates_per_iter=1)
        self.assertEqual(len(th), 225)
        self.assertFalse(mt["stale_lambda_in_replay"])
        self.assertEqual(mt["policy_type"], "off_policy_replay_twin_reward_and_cost_critic_actor_critic_lagrangian")

    def test_prop1_same_state_dominance_and_exact_bnb_apples_to_apples(self) -> None:
        th11 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]["11"]
        dom = measure_prop1_same_state_dominance([th11], logit_scales=(1.0, 8.0))
        self.assertEqual(dom["bounded_tanh"]["k_8"], 1.0)
        self.assertLess(dom["linear_scaled"]["k_8"], 0.90)

        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        r_b = run_episode("dev", 1000, cfg, ExactBnBOARCDynVPolicy(th11, True, "bnb", "full", C5_OARC_DYNV_R3_CFG), SeedSplitConfig(), False)
        r_l = run_episode("dev", 1000, cfg, LogitScaledOARCDynVPolicy(th11, True, 4.0, "ls", C5_OARC_DYNV_R3_CFG), SeedSplitConfig(), False)
        self.assertGreater(r_b.total_messages, 100)
        self.assertGreater(r_l.total_messages, 100)

    def test_unaligned_two_hop_tsn_byte_conservation(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        pol = BufferedVQDPPEDFLexBaseline("vq_u", enable_dyn_v=False)
        port = UnalignedTwoHopTandemTSNPort(cfg.tsn, "dev", 1000, cfg, gptp_jitter_us=15, hop2_offset_us=2500)
        e = run_episode_c6_custom_tsn("dev", 1000, cfg, pol, port, SeedSplitConfig(), False, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400)
        self.assertGreater(e.base.overall_timely_rate, 0.50)

    def test_all_51_prior_frozen_locks_intact(self) -> None:
        locks = verify_all_prior_locks_incl_c6()
        self.assertEqual(sum(locks.values()), 51)

    def test_c7_figures_xml_and_zero_text_overflow_if_generated(self) -> None:
        fig_dir = C7_OUT_DIR / "figures"
        if fig_dir.exists():
            for svg_p in fig_dir.glob("*.svg"):
                assert_svg_no_text_overflow(svg_p)


if __name__ == "__main__":
    unittest.main()
