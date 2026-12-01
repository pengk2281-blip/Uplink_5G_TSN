"""Unit tests for Stage C4 Pareto/Power Rigor, Fair-JWR, Clustered Bootstrap, Holm-Bonferroni & Config-Theory Identity."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget
from r20_6g_tsn.hetero_vq.ppo_lagrangian import _softplus
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    FairJointWindowReservationRule,
    _finite_survival_p99_ms,
    clustered_paired_bootstrap,
    holm_bonferroni_adjust,
    verify_all_prior_locks_incl_c3,
)
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR


class TestStageC4Rigor(unittest.TestCase):
    def test_config_and_checkpoint_constants_match_theory_v2(self) -> None:
        """Programmatically verify EVERY physical & checkpoint constant cited in THEORY_CLEAN_V2.md (Fixes C1 & D3)."""
        cfg = make_v4_cell_config()
        plc = next(c for c in cfg.classes if c.name == "motion_plc")
        vis = next(c for c in cfg.classes if c.name == "vision_sensor")
        self.assertAlmostEqual(plc.sla_target_timely, 0.98)
        self.assertEqual(plc.period_ns, 20 * MS)
        self.assertEqual(plc.deadline_choices_ns, (15 * MS,))
        self.assertEqual(episode_allowed_miss_budget(plc.sla_target_timely, plc.period_ns, cfg.episode_duration_ns), 5)

        self.assertAlmostEqual(vis.sla_target_timely, 0.90)
        self.assertEqual(vis.period_ns, 40 * MS)
        self.assertEqual(vis.deadline_choices_ns, (30 * MS,))
        self.assertEqual(episode_allowed_miss_budget(vis.sla_target_timely, vis.period_ns, cfg.episode_duration_ns), 12)
        self.assertAlmostEqual(cfg.channel.temporal_rho, 0.85)

        spd = StrictPrimalDualConfig()
        self.assertEqual(spd.train_episode_ms, 2000)
        self.assertEqual(spd.val_episode_ms, 4000)

        ths = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]
        min_wq = min(_softplus(t[224]) for t in ths.values())
        max_prb = max(0.08 * _softplus(t[223]) for t in ths.values())
        q_dom_worst = (2.0 * 4.0 + max_prb) / min_wq
        self.assertAlmostEqual(min_wq, 1.55925, places=4)
        self.assertAlmostEqual(max_prb, 0.06431, places=4)
        self.assertLessEqual(q_dom_worst, 5.18)

    def test_fair_jwr_pf_eliminates_starvation_and_stays_causal(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        r = run_episode("dev", 1000, cfg, FairJointWindowReservationRule("jwr_pf"), SeedSplitConfig(), False)
        self.assertTrue(r.all_protected_slas_met)
        # Fair JWR-PF must avoid single-UE starvation (unlike old JWR's ~5% W-UE!)
        self.assertGreater(r.class_worst_ue_rate["async_event"], 0.25)

    def test_clustered_bootstrap_and_holm_bonferroni(self) -> None:
        a = [[0.70 + 0.01 * s for _ in range(32)] for s in range(5)]
        b_det = [[0.60 for _ in range(32)]]
        res = clustered_paired_bootstrap(a, b_det, n_boot=1000)
        self.assertEqual(res["n_seeds_a"], 5)
        self.assertEqual(res["n_seeds_b"], 1)
        self.assertEqual(res["n_episode_clusters"], 32)
        self.assertEqual(res["boot_p_raw_str"], "< 1.0e-03")

        adj = holm_bonferroni_adjust({"t1": 0.0, "t2": 0.01, "t3": 0.04, "t4": 0.20}, n_boot=4000)
        self.assertAlmostEqual(adj["t1"]["p_holm_upper"], 4.0 / 4000.0, places=6)
        self.assertAlmostEqual(adj["t2"]["p_holm_upper"], 0.03, places=6)
        self.assertAlmostEqual(adj["t3"]["p_holm_upper"], 0.08, places=6)
        self.assertFalse(adj["t3"]["sig_005"])
        self.assertTrue(adj["t2"]["sig_005"])

    def test_true_survival_p99_no_max_outlier_contamination(self) -> None:
        # 100 total msgs, 99 completed (98 at 10ms, 1 outlier at 900ms), 1 dropped -> index 98 = 900ms
        # 100 total msgs, 98 completed (all 10ms), 2 dropped -> right-censored (None), NOT 100ms or 900ms!
        q_cens, frac = _finite_survival_p99_ms([10.0] * 98, 100)
        self.assertIsNone(q_cens)
        self.assertAlmostEqual(frac, 0.98)
        q_fin, frac2 = _finite_survival_p99_ms([10.0] * 99 + [15.0], 100)
        self.assertAlmostEqual(q_fin, 10.0)
        self.assertAlmostEqual(frac2, 1.0)

    def test_all_36_prior_frozen_locks_intact(self) -> None:
        locks = verify_all_prior_locks_incl_c3()
        self.assertEqual(locks, {"e4_locks": 11, "e4_1_locks": 13, "c1_locks": 2, "c2_locks": 3, "c3_locks": 7})


if __name__ == "__main__":
    unittest.main()
