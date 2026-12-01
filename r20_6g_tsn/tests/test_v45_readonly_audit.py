"""Unit & Smoke Tests for Pure Read-Only Inference-Only `v4.5-StdRL` Supplementary Audit."""
from __future__ import annotations

import json
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import (
    LogitScaledOARCDynVPolicy,
    measure_prop1_same_state_dominance,
)
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_NOCRC_R3_CFG, C5_OARC_DYNV_R3_CFG
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NO430_CFG
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import (
    LOO_NO430_R5_CFG,
    LOO_NOCBF_DYNV_CFG,
    LOO_NOCRC_R5_CFG,
    verify_all_71_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_TRAINED_BUNDLE


class TestV45ReadonlyAudit(unittest.TestCase):
    def test_all_71_prior_locks_untouched(self) -> None:
        v4_n, v45_n = verify_all_71_prior_locks_untouched()
        self.assertEqual(v4_n, 63)
        self.assertEqual(v45_n, 8)

    def test_loo_configs_single_flag_isolation(self) -> None:
        self.assertEqual(LOO_NOCRC_R5_CFG.c_crc, 0.0)
        self.assertEqual(LOO_NOCRC_R5_CFG.r_min, 5)
        self.assertTrue(LOO_NOCRC_R5_CFG.enable_dyn_v)
        self.assertEqual(C5_OARC_DYNV_NOCRC_R3_CFG.c_crc, 0.0)
        self.assertEqual(C5_OARC_DYNV_NOCRC_R3_CFG.r_min, 3)

        self.assertEqual(LOO_NOCBF_DYNV_CFG.r_min, -1)
        self.assertTrue(LOO_NOCBF_DYNV_CFG.enable_dyn_v)
        self.assertTrue(LOO_NOCBF_DYNV_CFG.always_430ms)

        self.assertFalse(LOO_NO430_R5_CFG.always_430ms)
        self.assertEqual(LOO_NO430_R5_CFG.r_min, 5)
        self.assertFalse(C6_LOO_NO430_CFG.always_430ms)
        self.assertEqual(C6_LOO_NO430_CFG.r_min, 3)

    def test_smoke_loo_prop1_and_32ue_transfer(self) -> None:
        bundle = json.loads(V45_TRAINED_BUNDLE.read_text(encoding="utf-8"))
        th = bundle["checkpoints"]["cppo_pid_bal_vq"]["11"]
        cfg_short = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        seed_cfg = SeedSplitConfig()

        for pol in (
            OARCv3CleanPolicy(th, True, "t_nc5", "full", LOO_NOCRC_R5_CFG),
            OARCv3CleanPolicy(th, True, "t_nb", "full", LOO_NOCBF_DYNV_CFG),
            OARCv3CleanPolicy(th, True, "t_n45", "full", LOO_NO430_R5_CFG),
            LogitScaledOARCDynVPolicy(th, False, 1.0, "t_lu5", C7_OARC_DYNV_R5_CFG),
            LogitScaledOARCDynVPolicy(th, True, 8.0, "t_b8", C5_OARC_DYNV_R3_CFG),
        ):
            r = run_episode("dev", 1000, cfg_short, pol, seed_cfg, False)
            self.assertGreaterEqual(r.class_timely_rate["async_event"], 0.0)

        # Prop. 1 same-state dominance on frozen CPPO weights
        dom = measure_prop1_same_state_dominance([th], logit_scales=(1.0, 8.0))
        self.assertGreaterEqual(dom["bounded_tanh"]["k_8"], 0.95)
        self.assertLess(dom["linear_scaled"]["k_8"], dom["bounded_tanh"]["k_8"])

        # 32-UE zero-retrain transfer smoke check (CPPO + 3GPP CG)
        cfg32 = make_scaled_cell_config("bw40_32ue")
        cfg32_short = make_scaled_cell_config("bw40_32ue")
        from dataclasses import replace
        cfg32_short = replace(cfg32, episode_duration_ns=1_000 * MS)
        r_cppo32 = run_episode("dev", 1000, cfg32_short, OARCv3CleanPolicy(th, True, "c32", "full", C7_OARC_DYNV_R5_CFG), seed_cfg, False)
        r_cg32 = run_episode("dev", 1000, cfg32_short, CGType1PFBaseline("cg32"), seed_cfg, False)
        self.assertGreaterEqual(r_cppo32.class_timely_rate["async_event"], 0.0)
        self.assertGreaterEqual(r_cg32.class_timely_rate["async_event"], 0.0)


if __name__ == "__main__":
    unittest.main()
