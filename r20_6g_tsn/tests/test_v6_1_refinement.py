"""Unit tests for v6.1 Core Refinement (`171/171` prior locks untouched, Proposition 4 risk-adaptive
predictive barrier `r_min=3` non-takeover invariant, `CausalExact1BatchBnBPolicy`, SLA-feasible
`NonCausalSLAFeasibleOracleBnB`, corrected 3GPP TS 38.214 Table 5.1.3.1-1 abstract LDPC channel,
and honest Proposition 6 assumptions)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import lex_cbf_tier_for_budget
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import make_v5_phy_cfg
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import NR3GPPCalibratedChannel
from r20_6g_tsn.std_rl.v6_1_core_refinement import (
    CausalExact1BatchBnBPolicy,
    FreedmanRiskAdaptiveCalibrator,
    NonCausalSLAFeasibleOracleBnB,
    OARC_V61_ADAPT_BASE_CFG,
    OARC_V61_PREDCBF_R3_CFG,
    OARCv46CrossLayerPolicy,
    TS38214_T5131_1_ABSTRACT_SINR_THRESH_DB,
    compute_honest_proposition6_table,
    make_abstract_ldpc_phy_channel,
)
from r20_6g_tsn.std_rl.v6_1_novq_pareto_trainer import verify_all_171_prior_locks_untouched
from r20_6g_tsn.std_rl.v6_1_unified_study import verify_v61_cert16_preflight_guard


class TestV61CoreRefinement(unittest.TestCase):
    def test_171_prior_locks_untouched(self) -> None:
        locks = verify_all_171_prior_locks_untouched()
        self.assertEqual(locks["frozen"], 96)
        self.assertEqual(locks["v52"], 17)
        self.assertEqual(locks["v53_dev"], 22)
        self.assertEqual(locks["v53_cert15"], 18)
        self.assertEqual(locks["v6_dev"], 18)
        self.assertEqual(locks["total"], 171)

    def test_pred_cbf_r3_not_locked_at_batch0_for_plc(self) -> None:
        cfg = make_v4_cell_config(5_000 * MS)
        plc_spec = next(c for c in cfg.classes if c.name == "motion_plc")
        b_plc = episode_allowed_miss_budget(plc_spec.sla_target_timely, plc_spec.period_ns, cfg.episode_duration_ns)
        self.assertEqual(b_plc, 5)
        # Under fixed r=5, PLC is permanently locked (`ct = 1`) from miss=0!
        self.assertEqual(lex_cbf_tier_for_budget(b_plc, 0, 5), 1)
        # Under v6.1 r_min=3, PLC starts OUTSIDE the barrier (`ct = 0`) so RL decides autonomously!
        self.assertEqual(OARC_V61_PREDCBF_R3_CFG.r_min, 3)
        self.assertTrue(OARC_V61_PREDCBF_R3_CFG.enable_pred_cbf)
        self.assertEqual(lex_cbf_tier_for_budget(b_plc, 0, OARC_V61_PREDCBF_R3_CFG.r_min), 0)
        self.assertEqual(lex_cbf_tier_for_budget(b_plc, 1, OARC_V61_PREDCBF_R3_CFG.r_min), 0)
        self.assertGreater(lex_cbf_tier_for_budget(b_plc, 2, OARC_V61_PREDCBF_R3_CFG.r_min), 0)

    def test_abstract_ldpc_channel_table_5131_1_and_equivalence(self) -> None:
        self.assertEqual(len(TS38214_T5131_1_ABSTRACT_SINR_THRESH_DB), 21)
        for i in range(20):
            self.assertLess(
                TS38214_T5131_1_ABSTRACT_SINR_THRESH_DB[i],
                TS38214_T5131_1_ABSTRACT_SINR_THRESH_DB[i + 1],
            )
        phy_cfg = make_v5_phy_cfg(min_mcs=0)
        ch_new = make_abstract_ldpc_phy_channel("abstract_ldpc_nom", "dev", 1016, phy_cfg)
        ch_old = NR3GPPCalibratedChannel(
            split="dev", episode_id=1016, num_ues=phy_cfg.num_ues, total_batches=phy_cfg.total_batches,
            cfg=phy_cfg.channel, sinr_offset_db=0.0, alpha_slope=2.60, target_bler=0.10,
            olla_step_down_db=0.50, olla_init_bias_db=-0.8, persistent_cqi_bias_db=0.0,
        )
        for m in range(21):
            self.assertEqual(ch_new._SINR_THRESH_DB[m], ch_old._SINR_THRESH_DB[m])

    def test_causal_exact_1batch_bnb_and_sla_feasible_oracle(self) -> None:
        cfg = make_v4_cell_config(2_000 * MS)
        sc = SeedSplitConfig()
        p_bnb = CausalExact1BatchBnBPolicy(oarc_cfg=OARC_V61_PREDCBF_R3_CFG)
        r_bnb = run_episode("dev", 1016, cfg, p_bnb, sc, False)
        self.assertTrue(r_bnb.all_protected_slas_met)
        self.assertGreater(r_bnb.class_timely_rate["async_event"], 0.65)
        self.assertGreater(r_bnb.class_worst_ue_rate["async_event"], 0.50)
        self.assertEqual(p_bnb.frontend.drift_triggers, 0)
        self.assertGreater(p_bnb.nodes_explored_total, 0)

        p_ora = NonCausalSLAFeasibleOracleBnB()
        r_ora = run_episode("dev", 1016, cfg, p_ora, sc, False)
        self.assertTrue(r_ora.all_protected_slas_met)
        self.assertGreater(r_ora.class_timely_rate["async_event"], 0.80)

    def test_honest_proposition6_explicit_assumptions(self) -> None:
        p6 = compute_honest_proposition6_table(empirical_bler20_met=0.875)
        self.assertIn("Gauss-Markov", p6["explicit_assumptions"])
        self.assertIn("NOT claiming a hard 100%", p6["explicit_assumptions"])
        self.assertEqual(p6["empirical_bler20_met_pct"], 87.5)

    def test_oarc_v46_adaptive_calibrator_and_cert16_guard(self) -> None:
        import json
        from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import V6_SLOT_ALIGNED_REW_BUNDLE

        th = json.loads(V6_SLOT_ALIGNED_REW_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_asym"]["11"]
        pol = OARCv46CrossLayerPolicy(th, "test_v46", OARC_V61_ADAPT_BASE_CFG, r_stress=5, record_cf_audit=True)
        self.assertIsInstance(pol.calibrator, FreedmanRiskAdaptiveCalibrator)
        cfg = make_v4_cell_config(5_000 * MS)
        r = run_episode("dev", 1016, cfg, pol, SeedSplitConfig(), False)
        self.assertTrue(r.all_protected_slas_met)
        self.assertLess(pol.summary_rates()["cbf_true_override_frac"], 0.05)

        with tempfile.TemporaryDirectory() as td:
            draft = Path(td) / "PROTOCOL_V6_1_CERT16_DRAFT.md"
            draft.write_text("# DRAFT\nAWAITING EXPLICIT USER APPROVAL\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                verify_v61_cert16_preflight_guard(draft, True)
            with self.assertRaises(PermissionError):
                verify_v61_cert16_preflight_guard(draft, False)
            bad = Path(td) / "PROTOCOL_V6_1_CERT16.md"
            bad.write_text("# Locked\nMissing hashes\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_v61_cert16_preflight_guard(bad, True)


if __name__ == "__main__":
    unittest.main()
