"""Pre-blind Verification Tests for P2 Mainline B Final Confirmation (`CERT14 [2640..2703]`).

ZERO `CERT14` episodes are touched during testing (`allow_cert=False` strictly enforced)!
Verifies:
  1. All `83/83` prior frozen SHA-256 locks + all `3/3` P2 checkpoint bundle SHA-256 hashes;
  2. Strict `CERT14` disjointness (`[2640..2703]`) and `PermissionError` guard;
  3. `FastOARCv3Scheduler` 100% bit-exact parity with `OARCv3CleanPolicy` on P2 PHY/PDCCH/Non-BLER/Raw regimes;
  4. Full end-to-end `TRAIN` smoke execution across Panels 1-4, stats, gates, report, and 4 SVGs;
  5. Zero-overflow, zero-overlap, zero-banned-token SVG verification at realistic `N=64` operating coordinates.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.std_rl.fast_oarc_kernel import FastOARCv3Scheduler
from r20_6g_tsn.std_rl.generate_p2_paper_figures import (
    assert_publication_svg_quality,
    generate_all_p2_figures,
)
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    build_nonbler_periodic_tscai_drift_messages,
    make_p13_phy_channel,
    make_pdcch_cfg,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.p2_mainline_b_cert14 import (
    CERT14_CF32_EPISODES,
    CERT14_EPISODES,
    P2_OUT_DIR,
    run_p2_confirmation,
    verify_p2_checkpoint_hashes,
)
from r20_6g_tsn.std_rl.run_p1_1_2_study import (
    NO_BBF_RAW_CFG,
    verify_all_83_prior_locks_untouched,
)


class TestP2Cert14PreBlind(unittest.TestCase):
    def test_01_all_83_prior_locks_and_3_p2_checkpoint_hashes_intact(self) -> None:
        self.assertEqual(verify_all_83_prior_locks_untouched(), 83)
        hashes = verify_p2_checkpoint_hashes()
        self.assertEqual(len(hashes), 3)
        proto = (P2_OUT_DIR / "PROTOCOL_P2.md").read_text(encoding="utf-8")
        for h in hashes.values():
            self.assertIn(h, proto)

    def test_02_cert14_strictly_disjoint_and_guard_enforced(self) -> None:
        self.assertEqual(len(CERT14_EPISODES), 64)
        self.assertEqual(CERT14_EPISODES[0], 2640)
        self.assertEqual(CERT14_EPISODES[-1], 2703)
        self.assertEqual(len(CERT14_CF32_EPISODES), 32)
        self.assertEqual(CERT14_CF32_EPISODES, CERT14_EPISODES[:32])
        # Strictly disjoint from TRAIN [0..999], DEV [1000..1999], CERT1..13 [2000..2639]
        prior = set(range(0, 2640))
        self.assertTrue(set(CERT14_EPISODES).isdisjoint(prior))
        with self.assertRaises(PermissionError):
            run_p2_confirmation(split="cert", allow_cert=False)

    def test_03_fast_oarc_bit_exact_parity_across_p2_regimes(self) -> None:
        th = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["asym_credit"]["11"]
        sc = SeedSplitConfig()
        cfg = make_v4_cell_config()

        cases = [
            ("sinr_nom", cfg, C7_OARC_DYNV_R5_CFG, None, make_p13_phy_channel("phy_sinr_bler_nominal", "train", 12, cfg)),
            ("sinr_olla", cfg, C7_OARC_DYNV_R5_CFG, None, make_p13_phy_channel("phy_sinr_bler_olla_shock", "train", 12, cfg)),
            ("pdcch8", make_pdcch_cfg(8), C7_OARC_DYNV_R5_CFG, None, None),
            ("tscai", cfg, C7_OARC_DYNV_R5_CFG, build_nonbler_periodic_tscai_drift_messages("train", 12, cfg), None),
            ("raw", cfg, NO_BBF_RAW_CFG, None, None),
        ]
        for tag, c_use, ocfg, cm, cc in cases:
            cc_a = make_p13_phy_channel("phy_sinr_bler_nominal", "train", 12, cfg) if tag == "sinr_nom" else (
                make_p13_phy_channel("phy_sinr_bler_olla_shock", "train", 12, cfg) if tag == "sinr_olla" else None
            )
            cc_b = make_p13_phy_channel("phy_sinr_bler_nominal", "train", 12, cfg) if tag == "sinr_nom" else (
                make_p13_phy_channel("phy_sinr_bler_olla_shock", "train", 12, cfg) if tag == "sinr_olla" else None
            )
            r_slow = run_episode("train", 12, c_use, OARCv3CleanPolicy(th, True, f"s_{tag}", "full", ocfg), sc, False, custom_messages=cm, custom_channel=cc_a)
            r_fast = run_episode("train", 12, c_use, FastOARCv3Scheduler(th, True, f"f_{tag}", "full", ocfg), sc, False, custom_messages=cm, custom_channel=cc_b)
            self.assertEqual(r_slow.class_timely_rate, r_fast.class_timely_rate, msg=f"mismatch on {tag}")
            self.assertEqual(r_slow.sla_shortfall_sum, r_fast.sla_shortfall_sum, msg=f"sf mismatch on {tag}")

    def test_04_end_to_end_train_smoke_all_panels_stats_gates_and_4_svgs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary = run_p2_confirmation(
                out_dir=tmp_dir,
                split="train",
                episodes=(10, 11),
                cf_episodes=(10, 11),
                seeds=(11, 22),
                cf_seeds=(11, 22),
                allow_cert=False,
                n_boot=100,
                max_workers=4,
                generate_figures=True,
                write_freeze_lock=False,
            )
            self.assertEqual(summary["prior_frozen_locks_verified"], 83)
            self.assertEqual(len(summary["tests_primary"]), 4)
            self.assertEqual(len(summary["tests_secondary"]), 6)
            self.assertEqual(len(summary["tests_exploratory"]), 20)
            self.assertIn("Gate_P2_Primary", summary["gates"])
            self.assertIn("Gate_P2_Secondary_Mechanism", summary["gates"])
            self.assertTrue((tmp_dir / "REPORT_P2_TRAIN_SMOKE.md").exists())
            fig_dir = tmp_dir / "figures"
            svgs = list(fig_dir.glob("*.svg"))
            self.assertEqual(len(svgs), 4)
            for p in svgs:
                assert_publication_svg_quality(p)

    def test_05_figures_clean_layout_on_realistic_dev64_values(self) -> None:
        """Verify zero overflow/overlap/banned-tokens on realistic DEV64 operating coordinates."""
        s_b1 = json.loads(Path("r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/summary_p1_b1.json").read_text(encoding="utf-8"))
        s_34 = json.loads(Path("r20_6g_tsn/artifacts/p1_3_4_credibility_20261130/summary_p1_3_4.json").read_text(encoding="utf-8"))
        # Build realistic mock P2 summary from DEV64 P1-B1 + P1-3/4 summaries
        ind_agg = dict(s_b1["ind_agg"])
        sh_agg_3 = {rg: dict(amap) for rg, amap in s_b1["sh_agg_3"].items()}
        # Fill missing r4/r2 for Learned_RD & Static_r5 using realistic nearby offsets
        ind_agg["AsymCredit_Static_r5"] = dict(ind_agg["AsymCredit_r5"])
        for rg in sh_agg_3:
            sh_agg_3[rg]["AsymCredit_Static_r5"] = {"all_slas_met_frac_mean": max(0.5, sh_agg_3[rg]["AsymCredit_r5"]["all_slas_met_frac_mean"] - 0.08)}
        for r, da, ds in ((4, 0.025, -0.025), (2, 0.075, -0.10)):
            ind_agg[f"Learned_RD_r{r}"] = {"async_event_rate_mean": ind_agg["Learned_RD_r5"]["async_event_rate_mean"] + da}
            for rg in sh_agg_3:
                sh_agg_3[rg][f"Learned_RD_r{r}"] = {"all_slas_met_frac_mean": sh_agg_3[rg]["Learned_RD_r5"]["all_slas_met_frac_mean"] + ds}

        mock_summary = {
            "n_episodes": 64,
            "n_seeds": 10,
            "ind_agg": ind_agg,
            "sh_agg_3": sh_agg_3,
            "raw_agg": s_b1["b1_raw_nobbf"],
            "cf_agg": s_b1["b1_cf"],
            "agg_by_scen": s_34["agg_by_scen"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_all_p2_figures(mock_summary, Path(tmp))
            self.assertEqual(len(paths), 4)
            for p in paths:
                assert_publication_svg_quality(p)


if __name__ == "__main__":
    unittest.main()
