"""Unit tests for Stage C8 Final `v4` Freeze: Complete VQ x DynV 2x2 arms, PLC P99 CI & Miss-Consequence
Breakdown, Global Cross-Family Holm FWER, SVG Zero-Overflow + Zero-Overlap Audit, and ALL 57/57 Prior Locks."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STATIC_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_OUT_DIR,
    _run_c8_regime_eps,
    clustered_2x2_interaction,
    clustered_mean_ci,
    compute_miss_consequence_breakdown,
    verify_all_prior_locks_incl_c7,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR


class TestStageC8FinalFreeze(unittest.TestCase):
    def test_novq_factorial_arms_and_miss_consequence_breakdown(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        ck = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
        th_nv = ck["bu4_rl_no_vq_buf_train"]["11"]
        for pol in (
            OARCv3CleanPolicy(th_nv, False, "nv_s5", "no_vq", C5_STATIC_R5_CFG, allow_lex_cbf_when_novq=True),
            OARCv3CleanPolicy(th_nv, False, "nv_d5", "no_vq", C7_OARC_DYNV_R5_CFG, allow_lex_cbf_when_novq=True),
            OARCv3CleanPolicy(th_nv, False, "nv_nc", "no_vq", C6_LOO_NOCBF_CFG, allow_lex_cbf_when_novq=False),
        ):
            agg, rows = _run_c8_regime_eps("nominal_inf", pol, "dev", (1000, 1001), False, cfg, SeedSplitConfig())
            self.assertEqual(agg["n_episodes"], 2)
            mc = compute_miss_consequence_breakdown({"11": rows})
            self.assertEqual(mc["total_rollouts"], 2)

    def test_clustered_mean_ci_and_2x2_interaction(self) -> None:
        mat = [[10.0 + 0.1 * s + 0.05 * (e % 4) for e in range(16)] for s in range(5)]
        ci = clustered_mean_ci(mat, n_boot=500)
        self.assertLessEqual(ci["ci95_low"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["ci95_high"])

        vd = [[0.85 for _ in range(16)] for _ in range(5)]
        vs = [[0.75 for _ in range(16)] for _ in range(5)]
        nd = [[0.95 for _ in range(16)] for _ in range(5)]
        ns = [[0.95 for _ in range(16)] for _ in range(5)]
        inter = clustered_2x2_interaction(vd, vs, nd, ns, n_boot=500)
        self.assertAlmostEqual(inter["mean_diff"], 0.10, places=4)

    def test_all_57_prior_frozen_locks_intact(self) -> None:
        locks = verify_all_prior_locks_incl_c7()
        self.assertEqual(sum(locks.values()), 57)

    def test_c8_figures_zero_overflow_and_zero_overlap_if_generated(self) -> None:
        fig_dir = C8_OUT_DIR / "figures"
        if fig_dir.exists():
            for svg_p in fig_dir.glob("*.svg"):
                assert_svg_clean_layout(svg_p)


if __name__ == "__main__":
    unittest.main()
