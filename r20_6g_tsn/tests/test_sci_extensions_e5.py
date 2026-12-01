"""Unit tests for Stage E4.1 B-Tier Closeout and Stage E5 SCI Q1/Q2 Extensions."""
from __future__ import annotations

import math
import unittest

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import BoundedUtilityHLGLexCBFPolicy, DEFAULT_LEX_R_HARD
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, generate_workload, keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ExactCombinatorialBUHLGPolicy,
    NonCausalOracleProtectedPolicy,
    ScalableBUHLGPolicy,
    ScalableEDFLexRuleAdapter,
    ScalableProtectedFirstWitness,
    VanillaPPOWithEDFLexWrapper,
    _BU4PickStep,
    bu4_actor_batch_backward_add,
    evaluate_bu4_batch_logprob,
    make_impairment_cfg_and_channel,
    make_scaled_cell_config,
    make_tsn_geometry_config,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e4_1_cert2_v4 import verify_e4_1_locks
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts
from r20_6g_tsn.hetero_vq.vq_rl import INPUT_DIM, num_policy_params


class TestSCIExtensionsE5(unittest.TestCase):
    def test_bu4_ppo_analytical_gradient_matches_finite_diff(self) -> None:
        dim = num_hlg_policy_params()
        theta = [0.25 * keyed_normal("grad_chk", 1, "t", i) for i in range(dim)]
        theta[224] = 0.85
        feats = [[0.4 * keyed_normal("grad_chk", 1, "f", u, k) for k in range(INPUT_DIM)] for u in range(4)]
        picks = [
            _BU4PickStep(
                options=[(0, 0, 1.0, 0.25, 1.4), (1, 1, 0.72, 0.55, 0.6), (2, 0, 1.0, 0.30, 0.0)],
                chosen_idx=1,
                old_log_prob=-1.0,
            ),
            _BU4PickStep(
                options=[(0, 1, 0.90, 0.25, 1.05), (3, 0, 0.80, 0.40, 0.0)],
                chosen_idx=2,  # STOP
                old_log_prob=-0.8,
            ),
        ]
        temp, w_lp, w_ent = 0.40, 0.75, 0.03
        grads = [0.0] * dim
        bu4_actor_batch_backward_add(theta, feats, picks, temp, w_lp, w_ent, grads, v_max=E3_7_V_MAX, use_lyap_drift=True)

        eps = 1e-5
        max_err = 0.0
        for idx in (0, 17, 95, 185, 212, 222, 223, 224):
            tp = list(theta)
            tm = list(theta)
            tp[idx] += eps
            tm[idx] -= eps
            lp_p, ent_p = evaluate_bu4_batch_logprob(tp, feats, picks, temp, v_max=E3_7_V_MAX, use_lyap_drift=True)
            lp_m, ent_m = evaluate_bu4_batch_logprob(tm, feats, picks, temp, v_max=E3_7_V_MAX, use_lyap_drift=True)
            fd = ((w_lp * lp_p + w_ent * ent_p) - (w_lp * lp_m + w_ent * ent_m)) / (2.0 * eps)
            max_err = max(max_err, abs(grads[idx] - fd))
        self.assertLess(max_err, 1e-6, f"Analytical gradient mismatch: max_err={max_err}")

    def test_scalable_adapter_bit_exact_on_nominal_and_runs_32ue(self) -> None:
        theta = [0.15 * keyed_normal("sc_chk", 1, "t", i) for i in range(num_hlg_policy_params())]
        theta[224] = 1.6
        cfg16 = make_v4_cell_config(episode_duration_ns=1_000_000_000)
        base = BoundedUtilityHLGLexCBFPolicy(
            theta, True, "base", "full", safety_kappa=1.28, v_max=E3_7_V_MAX,
            lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False,
        )
        scal = ScalableBUHLGPolicy(
            theta, True, "scal", "full", safety_kappa=1.28, v_max=E3_7_V_MAX,
            lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False,
        )
        r_base = run_episode("dev", 1000, cfg16, base, SeedSplitConfig(), allow_cert=False)
        r_scal = run_episode("dev", 1000, cfg16, scal, SeedSplitConfig(), allow_cert=False)
        self.assertEqual(r_base.decision_trace_sha256, r_scal.decision_trace_sha256)

        # Verify 32-UE / 40 MHz / 4 grants per slot runs cleanly with >2 grants/slot actually issued
        cfg32 = make_scaled_cell_config("bw40_32ue", episode_duration_ns=1_000_000_000)
        for pol in (scal, ScalableEDFLexRuleAdapter(), ScalableProtectedFirstWitness()):
            r32 = run_episode("dev", 1000, cfg32, pol, SeedSplitConfig(), allow_cert=False)
            self.assertEqual(len(r32.ue_timely_rate), 32)
            self.assertGreater(r32.costs["grants"], 600)  # >4 grants/batch needed for 32 UEs

    def test_exact_combinatorial_solver_and_impairments_zero_future_leakage(self) -> None:
        theta = [0.12 * keyed_normal("ex_chk", 2, "t", i) for i in range(num_hlg_policy_params())]
        theta[224] = 1.6
        theta_raw = theta[: num_policy_params()]
        cfg = make_v4_cell_config(episode_duration_ns=1_000_000_000)
        msgs = generate_workload("dev", 1001, cfg)
        cut_batches = 60
        cut_ns = cut_batches * 5_000_000 + 500_000
        msgs_mut = [m for m in msgs if m.born_ns < cut_ns]
        ch1 = InFCorrelatedChannel("dev", 1001, cfg.num_ues, cfg.total_batches, cfg.channel)
        ch2 = InFCorrelatedChannel("dev", 1001, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(cut_batches + 1, len(ch2.mcs_trace[u])):
                ch2.mcs_trace[u][b] = cfg.channel.min_mcs

        for pol in (
            ExactCombinatorialBUHLGPolicy(
                theta, True, "ex_bb", "full", safety_kappa=1.28, v_max=E3_7_V_MAX,
                lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False,
            ),
            VanillaPPOWithEDFLexWrapper(theta_raw, "ppo_raw_lex", DEFAULT_LEX_R_HARD),
            ScalableEDFLexRuleAdapter(),
        ):
            r1 = run_episode("dev", 1001, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs, custom_channel=ch1, max_batches=cut_batches)
            r2 = run_episode("dev", 1001, cfg, pol, SeedSplitConfig(), allow_cert=False, custom_messages=msgs_mut, custom_channel=ch2, max_batches=cut_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"Future leak in {pol.name}")

        # Verify TSN geometry, impairments & non-causal oracle run cleanly
        for tsn_nm in ("tsn_open_port", "tsn_tight_200us", "tsn_shifted_350us"):
            c_tsn = make_tsn_geometry_config(tsn_nm, episode_duration_ns=500_000_000)
            r_tsn = run_episode("dev", 1002, c_tsn, ScalableEDFLexRuleAdapter(), SeedSplitConfig(), allow_cert=False)
            self.assertGreater(r_tsn.total_messages, 0)
        for imp_nm in ("imp_cqi_noise_30pct", "imp_cqi_lag_2batch", "imp_harq_fb_delay_5ms", "imp_high_bler_20pct"):
            c_imp, ch_imp = make_impairment_cfg_and_channel(imp_nm, "dev", 1002)
            r_imp = run_episode("dev", 1002, c_imp, ScalableEDFLexRuleAdapter(), SeedSplitConfig(), allow_cert=False, custom_channel=ch_imp, max_batches=100)
            self.assertGreater(r_imp.costs["grants"], 0)
        r_or = run_episode("dev", 1002, cfg, NonCausalOracleProtectedPolicy(), SeedSplitConfig(), allow_cert=False, max_batches=100)
        self.assertGreater(r_or.costs["grants"], 0)

    def test_all_frozen_e4_and_e4_1_locks_untouched(self) -> None:
        self.assertEqual(len(verify_locked_artifacts()), 11)
        self.assertEqual(len(verify_e4_1_locks()), 13)


if __name__ == "__main__":
    unittest.main()
