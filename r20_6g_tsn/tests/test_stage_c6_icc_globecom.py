"""Unit tests for Stage C6 ICC/GLOBECOM External Baselines, Off-Policy SAC-Lag, Counterfactual Audit,
2-Hop Tandem TSN, Multi-Cell ICI, Cohen's d_z, All 44 Prior Frozen Locks & SVG XML Validity."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import (
    CGType1PFBaseline,
    CounterfactualAuditPolicy,
    MLWDFEDFLexBaseline,
    StandardVQDPPEDFLexBaseline,
    UnboundedUtilityOARCDynVPolicy,
    WideOARCDynVPolicy,
    train_sac_lag_aligned_seed,
)
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    TwoHopTandemTSNPort,
    VisionPriorityTSNPort,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C3_SAFERL_CKPTS, C5_OARC_DYNV_R3_CFG
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_OUT_DIR,
    E3_3_CKPTS,
    clustered_paired_bootstrap_es,
    verify_all_prior_locks_incl_c5,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR


class TestStageC6ICCGlobecom(unittest.TestCase):
    def test_external_wireless_tsn_baselines_run_causally(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        for pol in (CGType1PFBaseline("cg"), MLWDFEDFLexBaseline("mlwdf"), StandardVQDPPEDFLexBaseline("vqdpp")):
            r = run_episode("dev", 1000, cfg, pol, SeedSplitConfig(), False)
            self.assertGreater(r.total_messages, 100)
            self.assertGreater(r.class_timely_rate["motion_plc"], 0.90)

    def test_counterfactual_audit_bit_exact_with_oarc_dynv_r3(self) -> None:
        # Use full 5 s episode so allowed_budget B_plc=5 > r_min=3 (realistic nominal budget!)
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        th11 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]["11"]
        p_live = OARCv3CleanPolicy(th11, True, "live", "full", C5_OARC_DYNV_R3_CFG)
        p_aud = CounterfactualAuditPolicy(th11, "aud", C5_OARC_DYNV_R3_CFG)
        r_live = run_episode("dev", 1000, cfg, p_live, SeedSplitConfig(), False)
        r_aud = run_episode("dev", 1000, cfg, p_aud, SeedSplitConfig(), False)
        self.assertEqual(r_live.decision_trace_sha256, r_aud.decision_trace_sha256)
        st = p_aud.summary_rates()
        self.assertGreaterEqual(st["rl_unchanged_grant_frac"], 0.95)
        self.assertGreaterEqual(st["mean_v_t"], 0.35)

    def test_wide_ppo_and_unbounded_wrappers(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        th_w = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]["ppo_bu4_wide_h24_aligned"]["11"]
        th_vq = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]["11"]
        r1 = run_episode("dev", 1000, cfg, WideOARCDynVPolicy(th_w, "w", C5_OARC_DYNV_R3_CFG), SeedSplitConfig(), False)
        r2 = run_episode("dev", 1000, cfg, UnboundedUtilityOARCDynVPolicy(th_vq, True, "ub", "full", C5_OARC_DYNV_R3_CFG), SeedSplitConfig(), False)
        self.assertGreater(r1.total_messages, 100)
        self.assertGreater(r2.total_messages, 100)

    def test_two_hop_tsn_vision_prio_and_multicell_ici(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        pol = CGType1PFBaseline("cg")
        p2 = TwoHopTandemTSNPort(cfg.tsn, "dev", 1000, cfg, gptp_jitter_us=15, hop2_xt_frames_per_cycle=3, hop2_xt_wire_bytes=400)
        e2 = run_episode_c6_custom_tsn("dev", 1000, cfg, pol, p2, SeedSplitConfig(), False, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400)
        self.assertGreater(e2.base.overall_timely_rate, 0.50)

        pv = VisionPriorityTSNPort(cfg.tsn, True, "dev", 1000, gptp_jitter_us=15)
        ev = run_episode_c6_custom_tsn("dev", 1000, cfg, pol, pv, SeedSplitConfig(), False, wired_xt_frames_per_cycle=5, wired_xt_wire_bytes=470)
        self.assertTrue(ev.base.all_protected_slas_met)

        ch_ici = MultiCellICIChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
        e_ici = run_episode("dev", 1000, cfg, pol, SeedSplitConfig(), False, custom_channel=ch_ici)
        self.assertGreater(e_ici.total_messages, 100)

        for mx in ("mix_plc_heavy", "mix_vision_heavy", "mix_bursty_exp", "ood_async_storm_2x"):
            cm = make_shifted_mix_cfg(mx, episode_duration_ns=1_000 * MS)
            self.assertEqual(cm.num_ues, 16)

    def test_sac_lag_mini_smoke_and_effect_size_bootstrap(self) -> None:
        th, mt = train_sac_lag_aligned_seed(seed=11, iterations=2, replay_batch_size=32, replay_updates_per_iter=1)
        self.assertEqual(len(th), 225)
        self.assertEqual(mt["policy_type"], "off_policy_replay_soft_actor_critic_lagrangian")
        # Effect size & Win/Tie/Loss check
        a = [[0.75 + 0.01 * s + 0.005 * (e % 3) for e in range(16)] for s in range(5)]
        b = [[0.65 + 0.01 * s for e in range(16)] for s in range(5)]
        res = clustered_paired_bootstrap_es(a, b, n_boot=500)
        self.assertGreater(res["cohens_dz"], 1.0)
        self.assertEqual(res["ep_win_tie_loss"], "16/0/0")
        self.assertEqual(res["boot_p_raw_str"], "< 2.0e-03")

    def test_all_44_prior_frozen_locks_intact(self) -> None:
        locks = verify_all_prior_locks_incl_c5()
        self.assertEqual(sum(locks.values()), 44)

    def test_c6_figures_xml_valid_if_generated(self) -> None:
        fig_dir = C6_OUT_DIR / "figures"
        if fig_dir.exists():
            for svg_p in fig_dir.glob("*.svg"):
                root = ET.fromstring(svg_p.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
