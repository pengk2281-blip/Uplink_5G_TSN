"""Unit tests for `v7.6` Reviewer Fortification (`310` Prior Locks + Cross-Timing & Intra-Class Credit)."""
from __future__ import annotations

import unittest

from r20_6g_tsn.hetero_vq.config import DECODE_FORWARD_NS, SeedSplitConfig, US
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import run_episode_zero_fallback_credit
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import HARQSlackExactMsgCollector
from r20_6g_tsn.std_rl.v7_6_reviewer_fortification import (
    StaticClassRuleCreditCollector,
    V76_LOCK_PATH,
    clopper_pearson_zero_failure_lb,
    compute_generalized_harq_slack_timing,
    extract_cert17_readonly_diagnostics,
    make_mixed_deadline_intraclass_cell_config,
    make_split_mac_kappa3_cell_config,
    verify_all_310_prior_locks_untouched,
)
from tools.audit_v7_6_fortification import run_audit_v76


class TestV76ReviewerFortification(unittest.TestCase):
    def test_generalized_timing_formula_kappa2_and_kappa3(self) -> None:
        k2 = compute_generalized_harq_slack_timing(DECODE_FORWARD_NS)
        k3 = compute_generalized_harq_slack_timing(5_500 * US)
        self.assertEqual(k2["kappa_u0_batches"], 1)
        self.assertEqual(k2["kappa_u1_batches"], 2)
        self.assertAlmostEqual(k2["tau_u0_gate_open_ms"], 14.6, places=3)
        self.assertEqual(k3["kappa_u0_batches"], 2)
        self.assertEqual(k3["kappa_u1_batches"], 3)
        self.assertAlmostEqual(k3["tau_u0_gate_open_ms"], 19.6, places=3)

    def test_cluster_valid_clopper_pearson_bounds(self) -> None:
        self.assertAlmostEqual(clopper_pearson_zero_failure_lb(64, 0.05, True) * 100.0, 94.40, places=2)
        self.assertAlmostEqual(clopper_pearson_zero_failure_lb(64, 0.05, False) * 100.0, 95.43, places=2)
        self.assertAlmostEqual(clopper_pearson_zero_failure_lb(192, 0.05, True) * 100.0, 98.10, places=2)

    def test_intraclass_mixed_deadline_collectors_distinguish_slack_from_class_id(self) -> None:
        cfg = make_mixed_deadline_intraclass_cell_config()
        sc = SeedSplitConfig()
        th = [0.0] * num_hlg_policy_params()
        th[222], th[224] = -0.5, 1.5
        c_harq = HARQSlackExactMsgCollector(th, 0.35, "t_v76", 1, shield_r_deploy=-1, beta_u1_margin=0.25, tau_u0_ms=14.6, assert_zero_fallback=True)
        c_cls = StaticClassRuleCreditCollector(th, 0.35, "t_v76", 1, shield_r_deploy=-1, beta_u1_margin=0.25, assert_zero_fallback=True)
        r1 = run_episode_zero_fallback_credit("dev", 1016, cfg, c_harq, sc, False)
        r2 = run_episode_zero_fallback_credit("dev", 1016, cfg, c_cls, sc, False)
        self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256)
        # Same forward actions under fixed theta, but DIFFERENT step_reward shaping events!
        self.assertNotEqual(c_harq.n_u1_margin_events, c_cls.n_u1_margin_events)
        self.assertEqual(c_harq.n_fallback_ptr_used, 0)
        self.assertEqual(c_cls.n_fallback_ptr_used, 0)

    def test_split_mac_kappa3_cell_and_readonly_cert17_diagnostics(self) -> None:
        prior = verify_all_310_prior_locks_untouched()
        self.assertEqual(prior["total"], 310)
        cfg_k3 = make_split_mac_kappa3_cell_config()
        self.assertEqual(cfg_k3.num_ues, 16)
        diag = extract_cert17_readonly_diagnostics()
        self.assertAlmostEqual(
            diag["per_packet_protected_rates_under_stress"]["HARQSlack_225p_VQ_Backstop"]["inf_bler20_cpt_pkt_timely_pct"],
            99.56,
            places=2,
        )
        self.assertEqual(diag["gen11_n_evaluated_arms"], 9)
        if V76_LOCK_PATH.exists():
            res = run_audit_v76()
            self.assertEqual(res["total_locks"], 313)


if __name__ == "__main__":
    unittest.main()
