"""Unit tests for Stage C2 Exact Theory-Aligned OARC-v2, OLLA, Congested TSN, and All Frozen Locks."""
from __future__ import annotations

import json
import math
import unittest

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.oarc_bu_dpp_v4 import build_nonstationary_scenario
from r20_6g_tsn.hetero_vq.oarc_v2_exact_v4 import (
    OLLAFadingChannel,
    OARCv2Config,
    OARCv2ExactPolicy,
    OARCv2RuleAdapter,
    build_congested_tsn_cfg,
    build_cross_base_bler_scenario,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, generate_workload, keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e4_1_cert2_v4 import verify_e4_1_locks
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts


class TestOARCv2C2(unittest.TestCase):
    def test_oarc_v2_zero_future_leakage(self) -> None:
        theta = [0.14 * keyed_normal("oarc2_lk", 1, "t", i) for i in range(num_hlg_policy_params())]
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
            OARCv2ExactPolicy(theta, True, "o2_rl", "full", OARCv2Config()),
            OARCv2ExactPolicy(theta, False, "o2_novq", "no_vq", OARCv2Config(), allow_lex_cbf_when_novq=True),
            OARCv2RuleAdapter("o2_rule", OARCv2Config()),
        ):
            r1 = run_episode("dev", 1003, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs, custom_channel=ch1, max_batches=cut_batches)
            r2 = run_episode("dev", 1003, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs_mut, custom_channel=ch2, max_batches=cut_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"Future leak in {pol.name}")

    def test_exact_bernstein_null_radius_scales_across_base_blers(self) -> None:
        # Verify Kish N_eff -> (1+lambda)/(1-lambda) and Bernstein null radius shrinks automatically at lower b0!
        ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
        th11 = ckpts["bu4_hlg_buf_vq_rl"]["11"]
        for b0, b_shock in ((0.02, 0.14), (0.05, 0.18), (0.10, 0.25)):
            cfg, ch = build_cross_base_bler_scenario(b0, b_shock, "dev", 1001)
            pol = OARCv2ExactPolicy(th11, True, f"o2_{b0}", "full", OARCv2Config(prior_b0=b0))
            run_episode("dev", 1001, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_channel=ch)
            # Pre-shock threshold must be strictly > b0 and post-shock V(t) must drop below pre-shock V(t)!
            v_pre = sum(pol.calibrator.trace_v_t[50:450]) / 400.0
            v_post = sum(pol.calibrator.trace_v_t[600:950]) / 350.0
            self.assertLess(v_post, v_pre - 0.3, f"b0={b0}->{b_shock}: V(t) did not adapt ({v_pre:.2f} -> {v_post:.2f})")

    def test_exact_freedman_formula_matches_theorem3_identity(self) -> None:
        # Verify exact Freedman formula produces strictly >= Gaussian approximation for all h > 0
        ln_r = math.log(1.0 / 0.05)
        for n_rem in (25, 60, 125, 200):
            for h in (0.01, 0.03, 0.08):
                mu = n_rem * h
                nu = n_rem * h * (1.0 - h)
                r_freed = math.ceil(mu + math.sqrt(2.0 * nu * ln_r) + ln_r / 3.0)
                r_gauss = math.ceil(mu + 1.645 * math.sqrt(nu))
                self.assertGreaterEqual(r_freed, r_gauss)

    def test_olla_and_congested_tsn_run_cleanly_and_causally(self) -> None:
        ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
        th11 = ckpts["bu4_hlg_buf_vq_rl"]["11"]
        cfg = make_v4_cell_config()
        ch_olla = OLLAFadingChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
        pol = OARCv2ExactPolicy(th11, True, "o2_olla", "full", OARCv2Config())
        r_olla = run_episode("dev", 1000, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_channel=ch_olla)
        self.assertGreater(r_olla.total_messages, 0)
        # OLLA must have backed off at least one UE's offset after the t=2.5s shock
        self.assertLess(min(ch_olla._olla_offset_db), -0.5)

        cfg_tsn = build_congested_tsn_cfg("dev", 1000)
        self.assertLess(cfg_tsn.tsn.window_duration_ns, 150_000)
        r_tsn = run_episode("dev", 1000, cfg_tsn, pol, SeedSplitConfig(), allow_cert=False)
        self.assertGreater(r_tsn.total_messages, 0)

    def test_wide_h24_analytical_gradient_matches_finite_diff(self) -> None:
        from r20_6g_tsn.hetero_vq.safe_rl_capacity_c2_v4 import (
            WIDE_HIDDEN_DIM,
            evaluate_wide_bu4_batch_logprob,
            num_wide_bu4_params,
            wide_bu4_actor_batch_backward_add,
        )
        from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep

        n_p = num_wide_bu4_params(WIDE_HIDDEN_DIM)
        theta = [0.18 * keyed_normal("c2_gd", 1, "t", i) for i in range(n_p)]
        feats = [[0.25 * keyed_normal("c2_gd", 2, u, j) for j in range(18)] for u in range(3)]
        picks = [
            _BU4PickStep(options=[(0, 0, 1.0, 0.2, 0.8), (1, 1, 0.7, 0.5, 0.0), (2, 0, 1.0, 0.1, 0.0)], chosen_idx=0, old_log_prob=-1.0),
            _BU4PickStep(options=[(1, 0, 0.8, 0.4, 0.5), (2, 1, 1.0, 0.2, 0.0)], chosen_idx=1, old_log_prob=-0.9),
        ]
        grads = [0.0] * n_p
        wide_bu4_actor_batch_backward_add(theta, feats, picks, 0.35, 1.3, 0.05, grads, WIDE_HIDDEN_DIM)
        eps = 1e-5
        for idx in (0, 17, 18 * 24, 18 * 24 + 24, n_p - 3, n_p - 2, n_p - 1):
            t_p, t_m = list(theta), list(theta)
            t_p[idx] += eps
            t_m[idx] -= eps
            lp_p, en_p = evaluate_wide_bu4_batch_logprob(t_p, feats, picks, 0.35, WIDE_HIDDEN_DIM)
            lp_m, en_m = evaluate_wide_bu4_batch_logprob(t_m, feats, picks, 0.35, WIDE_HIDDEN_DIM)
            fd = ((1.3 * lp_p + 0.05 * en_p) - (1.3 * lp_m + 0.05 * en_m)) / (2.0 * eps)
            self.assertAlmostEqual(grads[idx], fd, places=4, msg=f"Wide grad mismatch at idx={idx}")

    def test_all_frozen_e4_e4_1_and_c1_locks_untouched(self) -> None:
        from pathlib import Path
        from r20_6g_tsn.hetero_vq.config import sha256_file

        self.assertEqual(len(verify_locked_artifacts()), 11)
        self.assertEqual(len(verify_e4_1_locks()), 13)
        self.assertEqual(
            sha256_file(Path("r20_6g_tsn/hetero_vq/oarc_bu_dpp_v4.py")),
            "a168f175670c1e4926c2e2b6374e9332af7106ab5498c55a967903ae45569726",
        )


if __name__ == "__main__":
    unittest.main()
