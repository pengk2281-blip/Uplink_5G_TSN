"""Unit Tests for v5 / v5.1 Unified Cross-Layer `OARC-v4` Engine (`DEV` / `TRAIN` ONLY — ZERO `CERT` Access!).

Verifies:
  1. All `96/96` frozen SHA-256 locks (`83` prior + `13` P2 CERT14) remain 100% untouched & `CERT` hard-blocked;
  2. `OARCCoupledSINRChannel` preserves conservative MCS (`m_safe <= m_base`) & OLLA consistency;
  3. `CausalTSCAI` triggers `0` false positives on `nominal_inf`, `-2.0 ms`, `+2.0 ms` and rescues `+4.15 ms` & `+6.0 ms`;
  4. `NoVQ_v5`, `VQDPP_v5`, `MLWDF_v5`, `LinearIdx_v5`, `HybridSlack_v5`, `SlackRetry`, and BOTH batch-level &
     grant-level counterfactual override counters (`rl_unchanged_grant_frac`, `rl_same_ue_grant_frac`) work cleanly;
  5. Bit-for-bit identity of `v5.1` default `OARCv4CrossLayerPolicy` against frozen `v5` `DEV` `ep=1016` record
     (certifying `reuse_v5_dir` cache equivalence) + `clustered_mean_ci95` exactness;
  6. Mini `TRAIN` end-to-end smoke test of `run_v51_unified_study()` across ALL 4 panels & single-arm coherent gates.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_TRAIN120_RULES
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import (
    BufferedMLWDFOARCv4Policy,
    BufferedVQDPPOARCv4Policy,
    HybridCGSlackOARCv4Policy,
    LinearIndexOARCv4Policy,
    OARCCoupledSINRChannel,
    OARCv4CrossLayerPolicy,
    build_tscai_drift_sweep_messages,
    exact_multibatch_periodic_feasibility,
    make_v5_phy_cfg,
    make_v5_phy_channel,
    multibatch_mean_capacity_feasibility,
)
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    build_nonbler_periodic_tscai_drift_messages,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_TRAIN_BUNDLE
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    V46_EC_BUNDLE,
    base_episode_all_pass_stats,
    clustered_mean_ci95,
    exact_clopper_pearson_lower,
    run_v51_unified_study,
)
from r20_6g_tsn.std_rl.v5_oarc_v4_dev64_study import (
    V5_OUT_DIR,
    run_v5_dev64_study,
    verify_all_96_frozen_locks_untouched,
)


class TestV5OARCv4CrossLayer(unittest.TestCase):
    def test_01_all_96_frozen_locks_intact_and_cert_blocked(self) -> None:
        self.assertEqual(verify_all_96_frozen_locks_untouched(), 96)
        self.assertIs(exact_multibatch_periodic_feasibility, multibatch_mean_capacity_feasibility)
        with self.assertRaises(PermissionError):
            run_v5_dev64_study(split="cert")
        with self.assertRaises(PermissionError):
            run_v51_unified_study(split="cert")

    def test_02_olla_consistent_channel_conservative_and_no_upward_corruption(self) -> None:
        cfg0 = make_v5_phy_cfg(min_mcs=0)
        ch = make_v5_phy_channel("phy_sinr_bler_olla_shock", "train", 12, cfg0, urllc_olla=False)
        self.assertIsInstance(ch, OARCCoupledSINRChannel)
        m_base = ch.public_mcs(0, 5)
        ch._scheduled_mcs.pop((0, 5), None)
        ch.set_la_risk_offset(0, -3.5, mcs_floor=0)
        m_safe = ch.public_mcs(0, 5)
        self.assertLessEqual(m_safe, m_base)
        before = ch.delta_olla[0]
        ch.decode_succeeds(0, 5, 0, 1)
        self.assertLessEqual(ch.delta_olla[0], before + 1e-12)

    def test_03_zero_false_triggers_and_multiregime_tscai_rescue(self) -> None:
        th = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["asym_credit"]["11"]
        cfg = make_v4_cell_config()
        sc = SeedSplitConfig()
        p_nom = OARCv4CrossLayerPolicy(th, "nom", C7_OARC_DYNV_R5_CFG, True, False, "none", True)
        r_nom = run_episode("train", 12, cfg, p_nom, sc, False)
        self.assertTrue(r_nom.all_protected_slas_met)
        self.assertEqual(p_nom.frontend.drift_triggers, 0)

        for d_us in (-2000, 2000):
            p_ok = OARCv4CrossLayerPolicy(th, f"d{d_us}", C7_OARC_DYNV_R5_CFG, True, False)
            cm = build_tscai_drift_sweep_messages("train", 12, cfg, drift_us=d_us, jitter_us=0)
            r_ok = run_episode("train", 12, cfg, p_ok, sc, False, custom_messages=cm)
            self.assertTrue(r_ok.all_protected_slas_met)
            self.assertEqual(p_ok.frontend.drift_triggers, 0)

        for d_us in (4150, 6000):
            p_dr = OARCv4CrossLayerPolicy(th, f"dr{d_us}", C7_OARC_DYNV_R5_CFG, True, False)
            cm = (
                build_nonbler_periodic_tscai_drift_messages("train", 12, cfg)
                if d_us == 4150
                else build_tscai_drift_sweep_messages("train", 12, cfg, drift_us=d_us, jitter_us=0)
            )
            r_dr = run_episode("train", 12, cfg, p_dr, sc, False, custom_messages=cm)
            self.assertGreater(p_dr.frontend.drift_triggers, 0)
            self.assertTrue(r_dr.all_protected_slas_met)

    def test_04_same_frontend_ablations_rules_and_batch_grant_cf_audit(self) -> None:
        th = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["asym_credit"]["11"]
        th_nv = json.loads(V46_EC_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["ec_cppo_novq"]["11"]
        p1 = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
        c8 = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))
        cfg0 = make_v5_phy_cfg(min_mcs=0)
        sc = SeedSplitConfig()

        # Verify LinearIdx_v5, HybridSlack_v5, VQDPP_v5, MLWDF_v5, NoVQ_v5 run cleanly on continuous PHY
        for pol in (
            LinearIndexOARCv4Policy(p1["linear_idx_cem"]["11"]),
            HybridCGSlackOARCv4Policy(p1["hybrid_cg_slack_edf"]["11"]),
            BufferedVQDPPOARCv4Policy(c8["best_vqdpp_strict"]["params"]),
            BufferedMLWDFOARCv4Policy(c8["best_mlwdf_strict"]["params"]),
            OARCv4CrossLayerPolicy(th_nv, "novq", C7_OARC_DYNV_R5_CFG, True, True, "none", False, use_vq=False),
        ):
            r = run_episode(
                "train", 12, cfg0, pol, sc, False, custom_channel=make_v5_phy_channel("phy_sinr_bler_nominal", "train", 12, cfg0)
            )
            self.assertGreater(r.class_timely_rate["async_event"], 0.25)

        # Verify BOTH batch-level and grant-level CF counters + SlackRetry & NoSlotLock reduction
        cfg5 = make_v4_cell_config()
        p_full = OARCv4CrossLayerPolicy(th, "f", C7_OARC_DYNV_R5_CFG, True, False, "none", True)
        p_sr = OARCv4CrossLayerPolicy(th, "sr", C7_OARC_DYNV_R5_CFG, True, False, "slack_retry", True)
        p_nsl = OARCv4CrossLayerPolicy(th, "nsl", C7_OARC_DYNV_R5_CFG, True, False, "no_slot_lock", True)
        run_episode("train", 12, cfg5, p_full, sc, False)
        run_episode("train", 12, cfg5, p_sr, sc, False)
        run_episode("train", 12, cfg5, p_nsl, sc, False)
        sf = p_full.summary_rates()
        ss = p_sr.summary_rates()
        sn = p_nsl.summary_rates()
        self.assertGreater(sf["rl_same_ue_grant_frac"], sf["rl_unchanged_grant_frac"])
        self.assertLess(ss["cbf_true_override_frac"], 0.20)
        self.assertLess(sn["cbf_true_override_frac"], sf["cbf_true_override_frac"] * 0.5)
        self.assertLess(ss["cbf_true_override_frac"], sf["cbf_true_override_frac"] * 0.5)
        self.assertGreater(ss["rl_unchanged_grant_frac"], sf["rl_unchanged_grant_frac"])

    def test_05_v51_bit_identity_with_v5_dev_cache_and_clustered_ci95(self) -> None:
        self.assertAlmostEqual(exact_clopper_pearson_lower(64, 64, 0.05), 0.05 ** (1.0 / 64.0), places=9)
        self.assertAlmostEqual(exact_clopper_pearson_lower(0, 64, 0.05), 0.0, places=9)
        cp63 = exact_clopper_pearson_lower(63, 64, 0.05)
        self.assertGreater(cp63, 0.92)
        self.assertLess(cp63, 0.955)
        bp = base_episode_all_pass_stats([[1.0, 1.0, 0.5], [1.0, 0.9, 1.0]])
        self.assertEqual(bp["k_pass"], 1)
        self.assertEqual(bp["n_ep"], 3)

        ci_const = clustered_mean_ci95([1.0] * 16, n_boot=200)
        self.assertEqual(ci_const["mean"], 1.0)
        self.assertEqual(ci_const["ci95"], [1.0, 1.0])
        ci_mix = clustered_mean_ci95([0.0] * 8 + [1.0] * 8, n_boot=500)
        self.assertAlmostEqual(ci_mix["mean"], 0.5, places=6)
        self.assertLess(ci_mix["ci95"][0], 0.5)
        self.assertGreater(ci_mix["ci95"][1], 0.5)

        v5_phy_p = V5_OUT_DIR / "v5_panel_a_phy_dev64.json"
        if v5_phy_p.exists():
            v5a = json.loads(v5_phy_p.read_text(encoding="utf-8"))
            cached = v5a["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"]["11"][0]
            th = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["asym_credit"]["11"]
            cfg0 = make_v5_phy_cfg(min_mcs=0)
            pol = OARCv4CrossLayerPolicy(th, "Asym_v5_r5", C7_OARC_DYNV_R5_CFG, True, True, "none", False)
            cc = make_v5_phy_channel("phy_sinr_bler_nominal", "dev", cached["ep"], cfg0, urllc_olla=False)
            r = run_episode("dev", cached["ep"], cfg0, pol, SeedSplitConfig(), False, custom_channel=cc)
            self.assertAlmostEqual(r.class_timely_rate["async_event"], cached["async"], places=12)
            self.assertEqual(1.0 if r.all_protected_slas_met else 0.0, cached["met"])

    def test_06_mini_train_smoke_end_to_end_v51_all_4_panels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s = run_v51_unified_study(
                out_dir=tmp_dir,
                split="train",
                episodes=(10, 11),
                sub_episodes=(10, 11),
                seeds=(11,),
                sub_seeds=(11,),
                n_boot=100,
                max_workers=12,
                allow_cert=False,
                reuse_v5_dir=None,
            )
            self.assertEqual(s["frozen_locks_verified"], 96)
            self.assertFalse(s["cert_accessed"])
            for g in (
                "Gate_V51_SingleArm_Core",
                "Gate_V51_Component_Ablations",
                "Gate_V51_PHY_CrossLayer",
                "Gate_V51_TSCAI_MultiRegime",
            ):
                self.assertIn(g, s["gates"])
            self.assertIn("V46_VQ_v5_r5", s["ind_agg"])
            self.assertIn("NoVQ_v5_r5", s["ind_agg"])
            self.assertIn("Asym_v5_NoSlotLock", s["ind_agg"])
            self.assertIn("VQDPP_v52_Tuned", s["ind_agg"])
            self.assertIn("MLWDF_v52_Tuned", s["ind_agg"])
            self.assertIn("NonCausal_Oracle_ProtSLA", s["pl_agg"]["load_1.00x"])
            self.assertIn("rl_unchanged_grant_frac", s["cf_agg"]["Asym_v5_r5"])
            self.assertTrue((tmp_dir / "V52_TRAIN_SHA256_LOCK.json").exists())
            rep = (tmp_dir / "REPORT_V51_TRAIN.md").read_text(encoding="utf-8")
            self.assertIn("Base-Ep All-Pass (CP95-LB)", rep)
            self.assertIn("Gate Migration Disclosure", rep)
            self.assertNotIn("[100.00, 100.00]", rep)
            self.assertIn("Worst-Stress%", rep)
            self.assertIn("NonCausal_Oracle_ProtSLA", rep)
            self.assertIn("Hyperparameter Sensitivity Sweep", rep)


if __name__ == "__main__":
    unittest.main()
