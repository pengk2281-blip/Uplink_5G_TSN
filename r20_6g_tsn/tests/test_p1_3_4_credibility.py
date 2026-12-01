"""Unit tests and TRAIN-only physics calibration checks for P1-3 & P1-4."""
from __future__ import annotations

import json
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.physics import generate_workload
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STATIC_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    AsyncOnlyEDFCeilingPolicy,
    SINRMarginBLERChannel,
    build_nonbler_async_burst_messages,
    build_nonbler_periodic_tscai_drift_messages,
    compute_exogenous_grant_capacity_bound,
    make_load_scaled_cfg,
    make_p13_phy_channel,
    make_pdcch_cfg,
)
from r20_6g_tsn.std_rl.p1_linear_and_hybrid import (
    HybridCGSlackAwareTunedEDFPolicy,
    HybridCGStrictTunedEDFPolicy,
    LinearIndexOARCPolicy,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_TRAIN_BUNDLE, verify_all_83_prior_locks_untouched


class TestP134Credibility(unittest.TestCase):
    def test_01_all_83_frozen_locks_intact(self) -> None:
        verify_all_83_prior_locks_untouched()

    def test_02_sinr_margin_bler_curve_chase_and_real_olla(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        sp = SeedSplitConfig()
        ch_nom = make_p13_phy_channel("phy_sinr_bler_nominal", "train", 12, cfg)
        ch_shk = make_p13_phy_channel("phy_sinr_bler_olla_shock", "train", 12, cfg)

        # 1. Exact 10.0% BLER at 0 dB margin and strict monotonicity
        self.assertAlmostEqual(ch_nom.bler_for_margin(0.0), 0.10, places=6)
        self.assertLess(ch_nom.bler_for_margin(2.0), 0.01)
        self.assertGreater(ch_nom.bler_for_margin(-1.5), 0.50)
        self.assertGreater(ch_nom.bler_for_margin(-1.0), ch_nom.bler_for_margin(0.0))
        self.assertGreater(ch_nom.bler_for_margin(0.0), ch_nom.bler_for_margin(1.0))

        # 2. Run on TRAIN ep 12 with frozen AsymCredit sd=11
        b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
        th = b1["checkpoints"]["asym_credit"]["11"]
        pol_n = OARCv3CleanPolicy(th, True, "test_nom", "full", C7_OARC_DYNV_R5_CFG)
        pol_s = OARCv3CleanPolicy(th, True, "test_shk", "full", C7_OARC_DYNV_R5_CFG)
        r_n = run_episode("train", 12, cfg, pol_n, sp, False, custom_channel=ch_nom)
        r_s = run_episode("train", 12, cfg, pol_s, sp, False, custom_channel=ch_shk)

        emp_n = ch_nom.init_nack_count / float(max(1, ch_nom.init_tx_count))
        emp_s = ch_shk.init_nack_count / float(max(1, ch_shk.init_tx_count))
        mcs_n = ch_nom.sum_pub_mcs / float(max(1, ch_nom.cnt_pub_mcs))
        mcs_s = ch_shk.sum_pub_mcs / float(max(1, ch_shk.cnt_pub_mcs))
        print(
            f"\n  [TRAIN ep=12 PHY] SINR-Nom: BLER={emp_n*100:.2f}% mean_MCS={mcs_n:.2f} Met={r_n.all_protected_slas_met} Async={r_n.class_timely_rate['async_event']*100:.2f}% | "
            f"SINR-OLLA: BLER={emp_s*100:.2f}% mean_MCS={mcs_s:.2f} Met={r_s.all_protected_slas_met} Async={r_s.class_timely_rate['async_event']*100:.2f}%",
            flush=True,
        )
        self.assertGreaterEqual(emp_n, 0.05)
        self.assertLessEqual(emp_n, 0.20)
        self.assertGreater(emp_s, emp_n + 0.05)
        # OLLA actively adapted delta_olla from initial values
        self.assertTrue(any(abs(d - ch_nom.olla_init_bias_db) > 0.05 for d in ch_nom.delta_olla))
        self.assertTrue(any(d < ch_shk.olla_init_bias_db - 0.5 for d in ch_shk.delta_olla))

    def test_03_pdcch_4_6_8_dci_and_all_policy_classes_compatible(self) -> None:
        b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
        p1 = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))
        sp = SeedSplitConfig()
        pols = [
            OARCv3CleanPolicy(b1["checkpoints"]["asym_credit"]["11"], True, "a", "full", C7_OARC_DYNV_R5_CFG),
            OARCv3CleanPolicy(b1["checkpoints"]["asym_credit"]["11"], True, "st", "full", C5_STATIC_R5_CFG),
            LinearIndexOARCPolicy(p1["checkpoints"]["linear_idx_cem"]["11"], "lin", C7_OARC_DYNV_R5_CFG),
            HybridCGSlackAwareTunedEDFPolicy(p1["checkpoints"]["hybrid_cg_slack_edf"]["11"], "hsl", C7_OARC_DYNV_R5_CFG),
            HybridCGStrictTunedEDFPolicy(p1["checkpoints"]["hybrid_cg_strict_edf"]["11"], "hst"),
            CGType1PFBaseline("cg"),
        ]
        asym_rates = []
        for dci in (4, 6, 8):
            cfg = make_pdcch_cfg(dci, episode_duration_ns=2_000 * MS)
            for idx, pol in enumerate(pols):
                r = run_episode("train", 14, cfg, pol, sp, False)
                self.assertGreater(r.class_timely_rate["async_event"], 0.40)
                if idx == 0:
                    asym_rates.append(r.class_timely_rate["async_event"])
        print(f"\n  [TRAIN ep=14 PDCCH 4/6/8] AsymCredit Async={[round(x*100, 2) for x in asym_rates]}%", flush=True)
        self.assertGreater(asym_rates[1], asym_rates[0])
        self.assertGreaterEqual(asym_rates[2], asym_rates[1] - 0.01)

    def test_04_load_sweep_monotonic_and_capacity_bound(self) -> None:
        sp = SeedSplitConfig()
        bounds = []
        counts = []
        ceil_rates = []
        for lm in (0.50, 0.75, 1.00, 1.25, 1.50):
            cfg = make_load_scaled_cfg(lm, episode_duration_ns=2_000 * MS)
            cb = compute_exogenous_grant_capacity_bound("train", (10, 11, 12), cfg)
            bounds.append(cb["grant_cap_async_bound_mean"])
            counts.append(cb["mean_async_msgs_per_ep"])
            r_c = run_episode("train", 10, cfg, AsyncOnlyEDFCeilingPolicy(), sp, False)
            ceil_rates.append(r_c.class_timely_rate["async_event"])
        print(f"\n  [TRAIN Load 0.50..1.50x] msgs={counts} | cap_bound={bounds} | ceil={[round(x*100, 1) for x in ceil_rates]}%", flush=True)
        for i in range(len(counts) - 1):
            self.assertGreater(counts[i + 1], counts[i])
            self.assertLessEqual(bounds[i + 1], bounds[i] + 1e-6)

    def test_05_nonbler_burst_and_tscai_drift_nondegenerate(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        sp = SeedSplitConfig()
        base_m = generate_workload("train", 20, cfg)
        burst_m = build_nonbler_async_burst_messages("train", 20, cfg)
        drift_m = build_nonbler_periodic_tscai_drift_messages("train", 20, cfg)

        n_prot_base = sum(1 for m in base_m if m.class_name != "async_event")
        n_prot_burst = sum(1 for m in burst_m if m.class_name != "async_event")
        n_asy_base = sum(1 for m in base_m if m.class_name == "async_event")
        n_asy_burst = sum(1 for m in burst_m if m.class_name == "async_event")
        self.assertEqual(n_prot_base, n_prot_burst)
        self.assertGreater(n_asy_burst, int(1.6 * n_asy_base))
        self.assertEqual(len(base_m), len(drift_m))

        b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
        th = b1["checkpoints"]["asym_credit"]["11"]
        pol_b = OARCv3CleanPolicy(th, True, "b", "full", C7_OARC_DYNV_R5_CFG)
        pol_d = OARCv3CleanPolicy(th, True, "d", "full", C7_OARC_DYNV_R5_CFG)
        r_b = run_episode("train", 20, cfg, pol_b, sp, False, custom_messages=burst_m)
        r_d = run_episode("train", 20, cfg, pol_d, sp, False, custom_messages=drift_m)
        print(
            f"\n  [TRAIN ep=20 Non-BLER] Burst: Met={r_b.all_protected_slas_met} PLC={r_b.class_timely_rate['motion_plc']*100:.2f}% Vis={r_b.class_timely_rate['vision_sensor']*100:.2f}% Async={r_b.class_timely_rate['async_event']*100:.2f}% | "
            f"TSCAI-Drift: Met={r_d.all_protected_slas_met} PLC={r_d.class_timely_rate['motion_plc']*100:.2f}% Vis={r_d.class_timely_rate['vision_sensor']*100:.2f}% Async={r_d.class_timely_rate['async_event']*100:.2f}%",
            flush=True,
        )
        self.assertGreater(r_b.class_timely_rate["async_event"], 0.25)
        self.assertGreater(r_d.class_timely_rate["motion_plc"], 0.85)


if __name__ == "__main__":
    unittest.main()
