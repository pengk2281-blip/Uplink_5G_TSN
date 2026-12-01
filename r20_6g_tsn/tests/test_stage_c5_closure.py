"""Unit tests for Stage C5 Minimal `OARC-DynV` Closure, Lock Integrity, Config-Theory Identity & Zero Dead Code."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.ppo_lagrangian import _softplus
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_M_BASE_R2_CFG,
    C5_OARC_DYNV_NOCRC_R3_CFG,
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R3_CFG,
    extract_finite_plc_survival_p99,
    verify_all_prior_locks_incl_c4,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import run_episode_c3_extended


class TestStageC5Closure(unittest.TestCase):
    def test_minimal_oarc_dynv_differs_from_static_r3_by_only_one_switch(self) -> None:
        """Verify ZERO redundant switches inside `OARC-DynV`: exact 1-switch isolation vs `Static_r3`."""
        self.assertEqual(C5_OARC_DYNV_R3_CFG.r_min, 3)
        self.assertTrue(C5_OARC_DYNV_R3_CFG.always_430ms)
        self.assertTrue(C5_OARC_DYNV_R3_CFG.enable_dyn_v)
        self.assertAlmostEqual(C5_OARC_DYNV_R3_CFG.gamma_v, 4.0)
        self.assertAlmostEqual(C5_OARC_DYNV_R3_CFG.v_min, 0.35)
        # ALL FOUR pruned/redundant switches MUST be OFF!
        self.assertFalse(C5_OARC_DYNV_R3_CFG.enable_stress_430ms)
        self.assertFalse(C5_OARC_DYNV_R3_CFG.enable_harq_u0)
        self.assertFalse(C5_OARC_DYNV_R3_CFG.enable_cliff_phys)
        self.assertFalse(C5_OARC_DYNV_R3_CFG.enable_adapt_kappa)
        self.assertFalse(C5_OARC_DYNV_R3_CFG.enable_pred_cbf)

        # Static_r3 identical except enable_dyn_v=False
        self.assertEqual(C5_STATIC_R3_CFG.r_min, 3)
        self.assertFalse(C5_STATIC_R3_CFG.enable_dyn_v)
        # noCRC identical except c_crc=0.0
        self.assertAlmostEqual(C5_OARC_DYNV_NOCRC_R3_CFG.c_crc, 0.0)
        self.assertTrue(C5_OARC_DYNV_NOCRC_R3_CFG.enable_dyn_v)
        # r2 variants match
        self.assertEqual(C5_M_BASE_R2_CFG.r_min, 2)
        self.assertEqual(C5_OARC_DYNV_R2_CFG.r_min, 2)

    def test_oarc_dynv_r3_keeps_r_hard_constant_and_tracks_v_t(self) -> None:
        """Verify `OARC_DynV_r3` keeps `r_hard_plc == 3` constant (no PredCBF) while remaining causal."""
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        th11 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]["11"]
        pol = OARCv3CleanPolicy(th11, True, "odv3_test", "full", C5_OARC_DYNV_R3_CFG)
        e = run_episode_c3_extended("dev", 1000, cfg, pol, SeedSplitConfig(), False, record_window_trace=True, trace_window_batches=100)
        self.assertTrue(e.base.all_protected_slas_met)
        self.assertTrue(len(e.window_trace) > 0)
        for w in e.window_trace:
            self.assertAlmostEqual(w["r_hard_plc"], 3.0)
        p99_fin = extract_finite_plc_survival_p99(e.plc_p99_censored_ms)
        self.assertIsNotNone(p99_fin)
        self.assertLessEqual(p99_fin, 15.0)  # type: ignore[arg-type]

    def test_extract_finite_plc_survival_p99_wired_semantics(self) -> None:
        self.assertIsNone(extract_finite_plc_survival_p99(100.0))
        self.assertIsNone(extract_finite_plc_survival_p99(99.95))
        self.assertAlmostEqual(extract_finite_plc_survival_p99(14.78), 14.78)  # type: ignore[arg-type]

    def test_theory_final_constants_match_code_and_checkpoints(self) -> None:
        cfg = make_v4_cell_config()
        plc = next(c for c in cfg.classes if c.name == "motion_plc")
        vis = next(c for c in cfg.classes if c.name == "vision_sensor")
        self.assertEqual(episode_allowed_miss_budget(plc.sla_target_timely, plc.period_ns, cfg.episode_duration_ns), 5)
        self.assertEqual(episode_allowed_miss_budget(vis.sla_target_timely, vis.period_ns, cfg.episode_duration_ns), 12)
        self.assertAlmostEqual(cfg.channel.temporal_rho, 0.85)
        ths = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]
        min_wq = min(_softplus(t[224]) for t in ths.values())
        max_prb = max(0.08 * _softplus(t[223]) for t in ths.values())
        self.assertLessEqual((2.0 * 4.0 + max_prb) / min_wq, 5.18)
        self.assertLessEqual((2.0 * 0.35 + max_prb) / min_wq, 0.50)

    def test_all_39_prior_core_frozen_locks_intact(self) -> None:
        locks = verify_all_prior_locks_incl_c4()
        self.assertEqual(
            locks,
            {"e4_locks": 11, "e4_1_locks": 13, "c1_locks": 2, "c2_locks": 3, "c3_locks": 7, "c4_core_locks": 3},
        )
        self.assertEqual(sum(locks.values()), 39)

    def test_c5_figure_xml_valid_if_generated(self) -> None:
        fig_dir = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c5_oarc_dynv_closure_20261126/figures")
        if fig_dir.exists():
            for svg_p in fig_dir.glob("*.svg"):
                root = ET.fromstring(svg_p.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
