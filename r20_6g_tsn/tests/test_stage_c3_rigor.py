"""Unit tests for Stage C3 Exact-Math OARC-v3, Realism Extensions, Baselines & Exact Bootstrap."""
from __future__ import annotations

import math
import unittest

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    JointWindowReservationRule,
    OLLAInspiredChannel,
    PerCycleJitterCrossTrafficTSNPort,
    format_boot_p,
    make_pure_sla_tighten_cfg,
    paired_episode_bootstrap,
    rl_vs_deterministic_bootstrap,
    rtt_shock_recovery_delay_fn,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import ProtectedFirstPolicy
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import (
    ExactFreedmanCausalCalibrator,
    OARCv3CleanPolicy,
    OARCv3Config,
    OARCv3RuleAdapter,
    exact_freedman_root,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


class TestStageC3Rigor(unittest.TestCase):
    def test_exact_freedman_quadratic_root_identity(self) -> None:
        """Verify `a*^2 / (2*(nu + M*a*/3)) == L` to 1e-12 and strictly exceeds linear approximation."""
        for nu, m_bound, delta in (
            (0.002, 0.015, 0.05),
            (4.5, 0.92, 0.05),
            (12.0, 0.85, 0.01),
            (0.5, 0.99, 0.05),
        ):
            L = math.log(1.0 / delta)
            a_star = exact_freedman_root(nu, m_bound, L)
            lhs = (a_star * a_star) / (2.0 * (nu + (m_bound * a_star) / 3.0))
            self.assertAlmostEqual(lhs, L, places=11)
            approx_under = math.sqrt(2.0 * nu * L) + (m_bound * L) / 3.0
            self.assertGreater(a_star, approx_under)

    def test_exact_geometric_series_ewma_batch_weights(self) -> None:
        """Verify batched EWMA updates match exact per-event geometric series `sum lam^k`, `sum lam^(2k)`."""
        lam = 0.993
        w0 = 40.0
        b0 = 0.10
        # Compare 12 single-TB updates (constant NACK rate 0.25) vs 3 batched updates of d=4 TBs
        w1_seq = w0
        w2_seq = 0.0
        s_seq = b0 * w0
        for _ in range(12):
            w1_seq = lam * w1_seq + 1.0
            w2_seq = (lam * lam) * w2_seq + 1.0
            s_seq = lam * s_seq + 0.25

        w1_bat = w0
        w2_bat = 0.0
        s_bat = b0 * w0
        for _ in range(3):
            d = 4
            d1 = lam ** d
            d2 = d1 * d1
            g1 = (1.0 - d1) / (1.0 - lam)
            g2 = (1.0 - d2) / (1.0 - lam * lam)
            w1_bat = d1 * w1_bat + g1
            w2_bat = d2 * w2_bat + g2
            s_bat = d1 * s_bat + 0.25 * g1

        self.assertAlmostEqual(w1_bat, w1_seq, places=12)
        self.assertAlmostEqual(w2_bat, w2_seq, places=12)
        self.assertAlmostEqual(s_bat, s_seq, places=12)

    def test_bidirectional_rtt_shock_and_recovery(self) -> None:
        """Verify RTT tracker rises immediately on +5 ms shock AND recovers back <= 2.0 ms after normalization."""
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        th = [0.0] * num_hlg_policy_params()
        th[224] = 1.6
        pol = OARCv3CleanPolicy(th, use_vq=True, name="o3_test", oarc_cfg=OARCv3Config())
        ext = run_episode_c3_extended(
            split="dev",
            episode_id=1000,
            cfg=cfg,
            policy=pol,
            seed_cfg=SeedSplitConfig(),
            allow_cert=False,
            feedback_delay_fn=rtt_shock_recovery_delay_fn(300, 700, 0.5, 5.5),
            record_window_trace=True,
            trace_window_batches=50,
        )
        tr = ext.window_trace
        self.assertGreaterEqual(len(tr), 18)
        pre_rtts = [r["obs_rtt_ms"] for r in tr if r["t_end_s"] <= 1.5]
        mid_rtts = [r["obs_rtt_ms"] for r in tr if 2.0 <= r["t_end_s"] <= 3.5]
        post_rtts = [r["obs_rtt_ms"] for r in tr if r["t_end_s"] >= 4.25]
        self.assertLessEqual(max(pre_rtts), 1.5)
        self.assertGreaterEqual(max(mid_rtts), 5.5)
        self.assertLessEqual(max(post_rtts), 1.5)
        # Verify dynamic V(t) drops during shock and strictly rebounds after RTT normalizes
        mid_v = min(r["v_t"] for r in tr if 2.0 <= r["t_end_s"] <= 3.5)
        post_v = tr[-1]["v_t"]
        self.assertLess(mid_v, 1.5)
        self.assertGreater(post_v, mid_v + 0.3)

    def test_extended_runner_bit_exact_with_frozen_env(self) -> None:
        """Verify `run_episode_c3_extended` reproduces frozen `env.run_episode` bit-for-bit when extensions are off."""
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        pol1 = OARCv3RuleAdapter("r1", OARCv3Config())
        pol2 = OARCv3RuleAdapter("r2", OARCv3Config())
        ref = run_episode("dev", 1001, cfg, pol1, SeedSplitConfig(), False)
        ext = run_episode_c3_extended("dev", 1001, cfg, pol2, SeedSplitConfig(), False)
        self.assertEqual(ext.base.decision_trace_sha256, ref.decision_trace_sha256)
        self.assertEqual(ext.base.timely_messages_gated, ref.timely_messages_gated)
        self.assertAlmostEqual(ext.base.p99_e2e_delay_ms, ref.p99_e2e_delay_ms, places=9)
        self.assertGreaterEqual(ext.p99_e2e_delay_censored_ms, ext.base.p99_e2e_delay_ms - 1e-9)
        self.assertGreaterEqual(ext.async_p99_censored_ms, ext.async_p99_completed_ms - 1e-9)
        self.assertGreaterEqual(ext.plc_p99_censored_ms, ext.plc_p99_completed_ms - 1e-9)

    def test_per_cycle_gptp_jitter_and_wired_cross_traffic(self) -> None:
        """Verify per-cycle gPTP jitter actually varies across cycles and wired cross-traffic genuinely runs."""
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        port = PerCycleJitterCrossTrafficTSNPort(cfg.tsn, True, "dev", 1000, gptp_jitter_us=15)
        offsets = [port.cycle_window_bounds(k)[0] - k * cfg.tsn.cycle_ns for k in range(20)]
        self.assertGreater(len(set(offsets)), 10)
        self.assertLessEqual(max(offsets) - min(offsets), 30_000)

        ext = run_episode_c3_extended(
            "dev",
            1000,
            cfg,
            JointWindowReservationRule(),
            SeedSplitConfig(),
            False,
            gptp_jitter_us=15,
            wired_xt_frames_per_cycle=3,
            wired_xt_wire_bytes=375,
        )
        self.assertGreater(ext.wired_xt_frames_sent, 1000)
        self.assertGreater(ext.base.class_timely_rate["motion_plc"], 0.90)

    def test_bidirectional_bler_channel_and_pure_tighten(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        ch = BidirectionalBLERChannel("dev", 1002, cfg.num_ues, cfg.total_batches, cfg.channel, 0.10, 0.25, 100, 250)
        res = run_episode_c3_extended("dev", 1002, cfg, OARCv3RuleAdapter(), SeedSplitConfig(), False, custom_channel=ch)
        self.assertGreater(res.base.total_messages, 100)

        cfg_pure = make_pure_sla_tighten_cfg()
        plc = next(c for c in cfg_pure.classes if c.name == "motion_plc")
        vis = next(c for c in cfg_pure.classes if c.name == "vision_sensor")
        self.assertAlmostEqual(plc.sla_target_timely, 0.99)
        self.assertAlmostEqual(vis.sla_target_timely, 0.95)

        ch_olla = OLLAInspiredChannel("dev", 1003, cfg.num_ues, cfg.total_batches, cfg.channel, shock_batch=150)
        res_o = run_episode_c3_extended("dev", 1003, cfg, ProtectedFirstPolicy(), SeedSplitConfig(), False, custom_channel=ch_olla)
        self.assertGreater(res_o.base.total_messages, 100)

    def test_exact_bootstrap_and_p_formatting(self) -> None:
        self.assertEqual(format_boot_p(0.0, 4000), "< 2.5e-04")
        self.assertEqual(format_boot_p(0.0255, 4000), "0.0255")
        b_det = paired_episode_bootstrap([0.8, 0.9, 0.85, 0.88] * 8, [0.6, 0.7, 0.65, 0.68] * 8, n_boot=1000)
        self.assertEqual(b_det["n_seeds_a"], 1)
        self.assertEqual(b_det["n_seeds_b"], 1)
        self.assertEqual(b_det["boot_p_str"], "< 1.0e-03")
        rl_mat = [[0.8 + 0.01 * s for _ in range(16)] for s in range(5)]
        det_vec = [0.6 for _ in range(16)]
        b_rl = rl_vs_deterministic_bootstrap(rl_mat, det_vec, n_boot=1000)
        self.assertEqual(b_rl["n_seeds_a"], 5)
        self.assertEqual(b_rl["n_seeds_b"], 1)
        self.assertGreater(b_rl["ci95_low"], 0.15)


if __name__ == "__main__":
    unittest.main()
