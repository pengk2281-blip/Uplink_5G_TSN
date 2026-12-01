"""Unit tests for Stage C1 OARC-BU-DPP algorithm, strict causality, and theorem bounds."""
from __future__ import annotations

import json
import unittest

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.oarc_bu_dpp_v4 import (
    CausalRiskCalibrator,
    OARCBUHLGPolicy,
    OARCConfig,
    OARCRuleAdapter,
    build_nonstationary_scenario,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, generate_workload, keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e4_1_cert2_v4 import verify_e4_1_locks
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts


class TestOARCC1(unittest.TestCase):
    def test_oarc_zero_future_leakage_rl_and_rule(self) -> None:
        theta = [0.14 * keyed_normal("oarc_lk", 1, "t", i) for i in range(num_hlg_policy_params())]
        theta[224] = 1.6
        cfg = make_v4_cell_config(episode_duration_ns=1_000_000_000)
        msgs = generate_workload("dev", 1003, cfg)
        cut_batches = 70
        cut_ns = cut_batches * 5_000_000 + 500_000
        msgs_mut = [m for m in msgs if m.born_ns < cut_ns]
        ch1 = InFCorrelatedChannel("dev", 1003, cfg.num_ues, cfg.total_batches, cfg.channel)
        ch2 = InFCorrelatedChannel("dev", 1003, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(cut_batches + 1, len(ch2.mcs_trace[u])):
                ch2.mcs_trace[u][b] = cfg.channel.min_mcs

        for pol in (
            OARCBUHLGPolicy(theta, True, "oarc_rl", "full", OARCConfig()),
            OARCBUHLGPolicy(theta, False, "oarc_novq", "no_vq", OARCConfig(), allow_lex_cbf_when_novq=True),
            OARCRuleAdapter("oarc_rule", OARCConfig()),
        ):
            r1 = run_episode("dev", 1003, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs, custom_channel=ch1, max_batches=cut_batches)
            r2 = run_episode("dev", 1003, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs_mut, custom_channel=ch2, max_batches=cut_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"Future leak in {pol.name}")

    def test_oarc_detects_high_bler_and_adapts_v_and_r_hard(self) -> None:
        ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
        th11 = ckpts["bu4_hlg_buf_vq_rl"]["11"]

        # Nominal run: V(t) stays near 4.0 and b_hat near 0.10
        pol_nom = OARCBUHLGPolicy(th11, True, "oarc_nom", "full", OARCConfig())
        cfg_nom = make_v4_cell_config()
        run_episode("dev", 1000, cfg_nom, pol_nom, SeedSplitConfig(), allow_cert=False)
        mean_v_nom = sum(pol_nom.calibrator.trace_v_t) / len(pol_nom.calibrator.trace_v_t)
        mean_b_nom = sum(pol_nom.calibrator.trace_b_hat) / len(pol_nom.calibrator.trace_b_hat)

        # High-BLER 20% run: causal tracker must detect elevated BLER -> lower V(t) and expand r_hard > 2!
        pol_hi = OARCBUHLGPolicy(th11, True, "oarc_hi", "full", OARCConfig())
        cfg_hi, ch_hi = make_impairment_cfg_and_channel("imp_high_bler_20pct", "dev", 1000)
        run_episode("dev", 1000, cfg_hi, pol_hi, SeedSplitConfig(), allow_cert=False, custom_channel=ch_hi)
        mean_v_hi = sum(pol_hi.calibrator.trace_v_t) / len(pol_hi.calibrator.trace_v_t)
        mean_b_hi = sum(pol_hi.calibrator.trace_b_hat) / len(pol_hi.calibrator.trace_b_hat)
        max_rh_hi = max(pol_hi.calibrator.trace_r_hard_plc_max)

        self.assertLess(mean_b_nom, 0.13)
        self.assertGreater(mean_b_hi, 0.15)
        self.assertLess(mean_v_hi, mean_v_nom - 0.5)
        self.assertGreater(max_rh_hi, 2)

    def test_oarc_detects_nonstationary_mid_episode_shock(self) -> None:
        ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
        th11 = ckpts["bu4_hlg_buf_vq_rl"]["11"]
        for nm in ("ns_bler_shock_25pct", "ns_bler_fade_combo", "ns_fade_storm_combo"):
            pol = OARCBUHLGPolicy(th11, True, "oarc_ns", "full", OARCConfig())
            cfg, msgs, ch = build_nonstationary_scenario(nm, "dev", 1001)
            res = run_episode("dev", 1001, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs, custom_channel=ch)
            self.assertGreater(res.total_messages, 0)
            # Second half (post-shock) must show lower mean V(t) than first half (pre-shock)!
            vt = pol.calibrator.trace_v_t
            v_first = sum(vt[50:450]) / 400.0
            v_second = sum(vt[600:950]) / 350.0
            self.assertLess(v_second, v_first - 0.2, f"{nm}: V(t) did not adapt post-shock ({v_first:.2f} -> {v_second:.2f})")

    def test_theorem1_conformal_deterministic_bound_holds_on_arbitrary_sequence(self) -> None:
        # Verify Theorem 1 deterministic inequality on an adversarial non-stationary binary miss sequence
        eps = 0.02
        eta = 0.35
        theta_max = 2.5
        theta = 0.0
        sat_cnt = 0
        seq = [0] * 40 + [1, 0, 1, 0, 1, 0, 0, 0] * 10 + [0] * 130  # 250 cycles with mid-job burst
        for z in seq:
            raw = theta + eta * (z - eps)
            if raw > theta_max:
                sat_cnt += 1
            theta = max(0.0, min(theta_max, raw))
        emp_miss = sum(seq) / float(len(seq))
        rhs = eps + theta_max / (eta * len(seq)) + sat_cnt / float(len(seq))
        self.assertLessEqual(emp_miss, rhs + 1e-12)

    def test_all_frozen_e4_and_e4_1_locks_untouched(self) -> None:
        self.assertEqual(len(verify_locked_artifacts()), 11)
        self.assertEqual(len(verify_e4_1_locks()), 13)


if __name__ == "__main__":
    unittest.main()
