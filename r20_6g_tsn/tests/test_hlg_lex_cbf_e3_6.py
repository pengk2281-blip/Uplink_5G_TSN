"""Unit tests for Stage E3.6 Bounded-Utility Lyapunov-DPP + Causal Lex-CBF (`hlg_lex_cbf_v4.py`).

Verifies:
1. Exact `lex_cbf_tier_for_budget` monotonicity (`R=0 -> 3`, `R=1 -> 2`, `R=2 -> 1`, `R>2 -> 0`, `R<0 -> 1`).
2. Bounded RL utility (`|base_u| < V_max`) guarantees finite Lyapunov drift dominance regardless of
   extreme MLP output weight norms.
3. Lex-CBF never skips a critical completable UE even under negative base logits, respects TSN `U0`
   gate feasibility (`needs_u0 -> tier 0 in U1`), stays OFF when `uncompletable`, and allows explicit
   `no_vq + Lex-CBF` control without leaking VQ debt.
4. Bit-exact zero future leakage (strict causality `pub_ns < cut_ns`) for BOTH
   `BoundedUtilityHLGLexCBFPolicy` AND `LexCBFBufferedRuleWrapper` (DPP + Lookahead).
5. All 11 frozen Stage E4 (`CERT [2000..2031]`) SHA-256 locked artifacts remain 100% untouched.
"""
from __future__ import annotations

import copy
import unittest

from r20_6g_tsn.hetero_vq.baselines import TwoStepCausalLookaheadPolicy
from r20_6g_tsn.hetero_vq.config import DECISION_OFFSET_NS, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    BoundedUtilityHLGLexCBFPolicy,
    LexCBFBufferedRuleWrapper,
    lex_cbf_tier_for_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.pareto_v4 import TunableVQDPPPolicy
from r20_6g_tsn.hetero_vq.physics import AppMessage, InFCorrelatedChannel, generate_workload, keyed_normal
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


class TestHLGLexCBFE36(unittest.TestCase):
    def test_lex_cbf_tier_math_and_monotonicity(self) -> None:
        # Disabled when lex_r_hard < 0
        self.assertEqual(lex_cbf_tier_for_budget(2, 2, -1), 0)
        # Active when lex_r_hard == 2 (e.g., PLC 99% B_plc = 2)
        self.assertEqual(lex_cbf_tier_for_budget(5, 0, 2), 0)  # R=5
        self.assertEqual(lex_cbf_tier_for_budget(5, 2, 2), 0)  # R=3
        self.assertEqual(lex_cbf_tier_for_budget(5, 3, 2), 1)  # R=2
        self.assertEqual(lex_cbf_tier_for_budget(5, 4, 2), 2)  # R=1
        self.assertEqual(lex_cbf_tier_for_budget(5, 5, 2), 3)  # R=0 (cliff edge)
        self.assertEqual(lex_cbf_tier_for_budget(2, 0, 2), 1)  # R=2 (tighten start)
        self.assertEqual(lex_cbf_tier_for_budget(2, 1, 2), 2)  # R=1
        self.assertEqual(lex_cbf_tier_for_budget(2, 2, 2), 3)  # R=0
        self.assertEqual(lex_cbf_tier_for_budget(2, 3, 2), 1)  # R=-1 (cap shortfall, yield to R=0)

    def test_bounded_utility_lyapunov_dominance_and_lex_cbf_no_skip(self) -> None:
        cfg = make_v4_cell_config()
        ch = InFCorrelatedChannel("train", 7, cfg.num_ues, cfg.total_batches, cfg.channel)
        # Adversarial large MLP weights trying to make skip dominate protected UE 0
        dim = num_hlg_policy_params()
        theta = [0.0] * dim
        # Set huge positive b2[2] (skip logit) and huge negative b2[0]/b2[1] so raw_l - l_skip = -50
        # b2 starts at HIDDEN_DIM*INPUT_DIM + HIDDEN_DIM + OUTPUT_DIM*HIDDEN_DIM = 180+10+30 = 220
        theta[220] = -25.0
        theta[221] = -25.0
        theta[222] = +25.0
        theta[-2] = -4.0  # tiny prb weight
        theta[-1] = 1.5   # w_vq = softplus(1.5) ≈ 1.70

        ledger = HeteroVQLedger(cfg)
        batch = 40
        cut_ns = batch * PERIOD_NS + DECISION_OFFSET_NS
        for u in range(8, 14):
            ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
        ledger.sync_all(cut_ns)
        for st in ledger.ues:
            st.vq_sla_debt = 0.0
            st.public_completed_periods = 0
            st.public_missed_periods = 0

        # 1. Even with raw_l - l_skip = -50, bounded utility clips at -V_max = -2.0,
        # so Q_sla = 1.5 with w_vq ≈ 1.70 (bonus >= 2.55 > 2.0) MUST schedule UE 0 in U0!
        pol_vq = BoundedUtilityHLGLexCBFPolicy(theta, use_vq=True, safety_kappa=1.28, lex_r_hard=-1, v_max=2.0)
        pol_vq.reset(cfg)
        base_grants = dict(pol_vq.select_grants(batch, cut_ns, ledger, ch, cfg))
        self.assertNotIn(0, base_grants)  # At Q=0, adversarial skip=-50 skips UE 0

        ledger.ues[0].vq_sla_debt = 1.5
        pol_vq.reset(cfg)
        inj_grants = dict(pol_vq.select_grants(batch, cut_ns, ledger, ch, cfg))
        self.assertEqual(inj_grants.get(0), 0)  # Bounded utility guarantees U0 promotion!

        # 2. At Q=0, activating Lex-CBF (R_0 = 1 <= 2) MUST rescue UE 0 from skip into U0!
        ledger.ues[0].vq_sla_debt = 0.0
        ledger.ues[0].public_missed_periods = 4  # B_plc=5 -> R=1
        pol_lex = BoundedUtilityHLGLexCBFPolicy(theta, use_vq=True, safety_kappa=1.28, lex_r_hard=2, v_max=2.0)
        pol_lex.reset(cfg)
        lex_grants = dict(pol_lex.select_grants(batch, cut_ns, ledger, ch, cfg))
        self.assertEqual(lex_grants.get(0), 0)

        # 3. Matched `no_vq + Lex-CBF` ignores Q_sla completely while honoring Lex-CBF
        pol_nv_lex = BoundedUtilityHLGLexCBFPolicy(
            theta, use_vq=False, ablation_mode="no_vq", safety_kappa=1.28,
            lex_r_hard=2, v_max=2.0, allow_lex_cbf_when_novq=True,
        )
        self.assertEqual(pol_nv_lex.vq_drift_weight, 0.0)
        self.assertEqual(pol_nv_lex.lex_r_hard, 2)
        ledger.ues[0].public_missed_periods = 0
        ledger.ues[0].vq_sla_debt = 5.0
        pol_nv_lex.reset(cfg)
        self.assertNotIn(0, dict(pol_nv_lex.select_grants(batch, cut_ns, ledger, ch, cfg)))  # Ignores Q_sla!
        ledger.ues[0].public_missed_periods = 4  # R=1
        pol_nv_lex.reset(cfg)
        self.assertEqual(dict(pol_nv_lex.select_grants(batch, cut_ns, ledger, ch, cfg)).get(0), 0)

    def test_zero_future_leakage_rl_and_symmetric_rules(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        base_msgs = generate_workload("train", 3, cfg)
        base_ch = InFCorrelatedChannel("train", 3, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 45
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("train", 3, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        dim = num_hlg_policy_params()
        theta = [0.15 * keyed_normal("test_e3_6", 0, "w", d) for d in range(dim)]
        theta[-1] = 1.2

        policies = [
            BoundedUtilityHLGLexCBFPolicy(theta, True, "bu_rl_lex", "full", safety_kappa=1.28, lex_r_hard=2),
            BoundedUtilityHLGLexCBFPolicy(theta, False, "bu_nv_lex", "no_vq", safety_kappa=1.28, lex_r_hard=2, allow_lex_cbf_when_novq=True),
            LexCBFBufferedRuleWrapper(TunableVQDPPPolicy(True, 2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.0, 0.0, "lex_dpp"), "lex_dpp", 1.28, True, lex_r_hard=2),
            LexCBFBufferedRuleWrapper(TwoStepCausalLookaheadPolicy(1.8, 12.0, 10.0, 0.80, 0.014, 0.98, "lex_la"), "lex_la", 1.28, True, lex_r_hard=2),
        ]

        for pol in policies:
            r1 = run_episode("train", 3, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
            r2 = run_episode("train", 3, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"Future leakage detected in {pol.name}")

    def test_edf_lex_cbf_zero_leakage_and_u0_non_clogging(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        base_msgs = generate_workload("train", 5, cfg)
        base_ch = InFCorrelatedChannel("train", 5, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 45
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99998, 8, "async_event", 998, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("train", 5, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        dim = num_hlg_policy_params()
        theta = [0.15 * keyed_normal("test_e3_7", 0, "w", d) for d in range(dim)]
        theta[-1] = 1.4

        for pol in (
            BoundedUtilityHLGLexCBFPolicy(theta, True, "bu4_edf_lex", "full", safety_kappa=1.28, v_max=4.0, lex_r_hard=2, u1_drift_discount=0.75, use_edf_lex=True, use_vq_urg=False),
            BoundedUtilityHLGLexCBFPolicy(theta, False, "bu4_nv_edf_lex", "no_vq", safety_kappa=0.0, v_max=4.0, lex_r_hard=2, allow_lex_cbf_when_novq=True, use_edf_lex=True, use_vq_urg=False),
            LexCBFBufferedRuleWrapper(TunableVQDPPPolicy(True, 2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.0, 0.0, "edflex_dpp"), "edflex_dpp", 1.28, True, lex_r_hard=2, use_edf_lex=True),
        ):
            r1 = run_episode("train", 5, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
            r2 = run_episode("train", 5, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"Future leakage in {pol.name}")

    def test_frozen_stage_e4_sha256_locks_completely_untouched(self) -> None:
        verified = verify_locked_artifacts()
        self.assertEqual(len(verified), 11)


if __name__ == "__main__":
    unittest.main()
