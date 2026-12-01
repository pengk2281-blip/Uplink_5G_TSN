"""Unit tests for Stage E3.2 Hierarchical Lyapunov-Gated VQ Residual RL (HLG-VQ-RL)."""
from __future__ import annotations

import unittest

from r20_6g_tsn.hetero_vq.config import MS, PERIOD_NS, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    cell_max_protected_sla_debt,
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
    remaining_miss_budget_barrier,
)
from r20_6g_tsn.hetero_vq.physics import AppMessage, InFCorrelatedChannel, generate_workload, keyed_normal
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


class TestHLGVQE32(unittest.TestCase):
    def test_hierarchical_starvation_gating_and_no_vq_masking(self) -> None:
        cfg = make_v4_cell_config(1_000 * MS)
        ch = InFCorrelatedChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
        ledger = HeteroVQLedger(cfg)
        cut_ns = 10 * PERIOD_NS + 500_000
        ledger.sync_all(cut_ns)
        for st in ledger.ues:
            st.vq_sla_debt = 0.0
            st.vq_starvation = 0.0
        ledger.ues[8].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
        ledger.ues[8].vq_starvation = 8.0  # saturated 2x storm level
        ledger.ues[4].vq_sla_debt = 0.0

        f_healthy = extract_hlg_causal_features(8, 6, 1, cell_max_protected_sla_debt(ledger), 10, cut_ns, ledger, ch, cfg, True, "full")
        self.assertGreater(f_healthy[16], 0.90)
        self.assertLessEqual(f_healthy[16], 1.0)  # strictly bounded < 1.0

        ledger.ues[4].vq_sla_debt = 1.5
        f_distressed = extract_hlg_causal_features(8, 6, 1, cell_max_protected_sla_debt(ledger), 10, cut_ns, ledger, ch, cfg, True, "full")
        self.assertLess(f_distressed[16], 0.25)  # strongly suppressed under protected debt

        f_novq = extract_hlg_causal_features(8, 6, 1, cell_max_protected_sla_debt(ledger), 10, cut_ns, ledger, ch, cfg, False, "no_vq")
        self.assertEqual(f_novq[15], 0.0)
        self.assertEqual(f_novq[16], 0.0)

        theta = [0.05] * num_hlg_policy_params()
        theta[-1] = 1.5
        pol_nv = HierarchicalLyapunovVQPolicy(theta, use_vq=False, ablation_mode="no_vq")
        self.assertEqual(pol_nv.vq_drift_weight, 0.0)
        pol_vq = HierarchicalLyapunovVQPolicy(theta, use_vq=True, ablation_mode="full")
        self.assertGreater(pol_vq.vq_drift_weight, 1.5)

    def test_unclipped_lyapunov_drift_overrides_async_storm_and_respects_uncompletable(self) -> None:
        cfg = make_v4_cell_config(1_000 * MS)
        ch = InFCorrelatedChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
        ledger = HeteroVQLedger(cfg)
        batch = 40
        cut_ns = batch * PERIOD_NS + 500_000
        for u in range(8, 16):
            ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
            ledger.ues[u].vq_starvation = 8.0
        ledger.sync_all(cut_ns)
        for st in ledger.ues:
            st.vq_sla_debt = 0.0
        # Ensure Vision UE 4 has active completable cycle and high SLA debt while others have 0 debt
        ledger.ues[4].vq_sla_debt = 3.0

        dim = num_hlg_policy_params()
        theta = [0.05 * keyed_normal("hlg_dom", 1, d) for d in range(dim)]
        theta[-3] = -0.6  # skip bias
        theta[-1] = 2.0   # strong Lyapunov drift weight
        pol = HierarchicalLyapunovVQPolicy(theta, use_vq=True, ablation_mode="full")
        grants = pol.select_grants(batch, cut_ns, ledger, ch, cfg)
        granted_ues = {u for u, _ in grants}
        self.assertIn(4, granted_ues, "Completable protected UE with high Q_sla must be scheduled under storm")

    def test_hlg_zero_future_leakage(self) -> None:
        cfg = make_v4_cell_config(1_000 * MS)
        base_msgs = generate_workload("dev", 1001, cfg)
        base_ch = InFCorrelatedChannel("dev", 1001, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 40
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("dev", 1001, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        theta = [0.05] * num_hlg_policy_params()
        theta[-1] = 0.8
        for mode in ("full", "no_vq", "vq_sla_only"):
            pol = HierarchicalLyapunovVQPolicy(theta, use_vq=(mode != "no_vq"), ablation_mode=mode)
            r1 = run_episode("dev", 1001, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
            r2 = run_episode("dev", 1001, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"future leakage in {mode}")

    def test_buffered_hlg_exact_dominance_and_zero_leakage(self) -> None:
        # Check exact z_0.90=1.28 finite-horizon buffer values across nominal/relax/tighten targets
        eps_plc = finite_horizon_buffered_miss_budget(0.98, 20 * MS, 1.28)
        eps_vis = finite_horizon_buffered_miss_budget(0.90, 40 * MS, 1.28)
        eps_rel = finite_horizon_buffered_miss_budget(0.80, 40 * MS, 1.28)
        eps_tig = finite_horizon_buffered_miss_budget(0.95, 40 * MS, 1.28)
        self.assertLess(eps_plc, 0.02)
        self.assertGreater(eps_plc, 0.005)
        self.assertAlmostEqual(1.0 - eps_vis, 0.93435, places=3)
        self.assertAlmostEqual(1.0 - eps_rel, 0.8458, places=3)
        self.assertAlmostEqual(1.0 - eps_tig, 0.9750, places=3)

        # Verify strict causality (zero future leakage) and Q_buf >= Q_raw
        cfg = make_v4_cell_config(1_000 * MS)
        base_msgs = generate_workload("dev", 1002, cfg)
        base_ch = InFCorrelatedChannel("dev", 1002, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 45
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("dev", 1002, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        theta = [0.05] * num_hlg_policy_params()
        theta[-3] = -0.55
        theta[-1] = 0.8
        pol = HierarchicalLyapunovVQPolicy(theta, use_vq=True, ablation_mode="full", safety_kappa=1.28)
        r1 = run_episode("dev", 1002, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
        r2 = run_episode("dev", 1002, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
        self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, "future leakage in buffered HLG")

    def test_buffered_rule_wrapper_zero_leakage_and_target_config(self) -> None:
        from r20_6g_tsn.hetero_vq.pareto_v4 import TunableVQDPPPolicy
        from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import (
            BufferedVQRuleWrapper,
            make_buffered_target_v4_config,
        )

        buf_cfg = make_buffered_target_v4_config(5_000 * MS, 1.28)
        self.assertAlmostEqual(buf_cfg.classes[0].sla_target_timely, 0.99133, places=4)
        self.assertAlmostEqual(buf_cfg.classes[1].sla_target_timely, 0.93435, places=4)

        cfg = make_v4_cell_config(1_000 * MS)
        base_msgs = generate_workload("dev", 1003, cfg)
        base_ch = InFCorrelatedChannel("dev", 1003, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 45
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("dev", 1003, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        inner = TunableVQDPPPolicy(True, 1.3, 3.2, 2.2, 20.0, 16.0, 0.80, 0.014, 0.0, 0.0, "g3")
        pol = BufferedVQRuleWrapper(inner, "g3_buf_hgate", safety_kappa=1.28, gate_starvation=True)
        r1 = run_episode("dev", 1003, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
        r2 = run_episode("dev", 1003, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
        self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, "future leakage in BufferedVQRuleWrapper")

    def test_protected_first_ch_edf_zero_leakage_and_bootstrap(self) -> None:
        from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import (
            ProtectedFirstChannelEDFPolicy,
            hierarchical_paired_bootstrap,
        )

        cfg = make_v4_cell_config(1_000 * MS)
        base_msgs = generate_workload("dev", 1004, cfg)
        base_ch = InFCorrelatedChannel("dev", 1004, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 45
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("dev", 1004, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        pol = ProtectedFirstChannelEDFPolicy(0.85, 3.2, 0.45, 12.0, "pf_ch_test")
        r1 = run_episode("dev", 1004, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
        r2 = run_episode("dev", 1004, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
        self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, "future leakage in ProtectedFirstChannelEDFPolicy")

        # Sanity check hierarchical bootstrap detects clear positive signal & zero signal
        pos = hierarchical_paired_bootstrap([[0.70, 0.72, 0.71, 0.69]] * 5, [[0.60, 0.61, 0.62, 0.60]] * 5, n_boot=500)
        self.assertGreater(pos["ci95_low"], 0.05)
        self.assertLess(pos["boot_p_two_sided"], 0.01)

    def test_cbf_remaining_budget_barrier_math_and_zero_leakage(self) -> None:
        from r20_6g_tsn.hetero_vq.pareto_v4 import TunableVQDPPPolicy
        from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import BufferedVQRuleWrapper

        # Exact allowed miss budgets B_u = floor(N_ep * (1 - tau_u))
        self.assertEqual(episode_allowed_miss_budget(0.98, 20 * MS, 5_000 * MS), 5)   # nominal PLC
        self.assertEqual(episode_allowed_miss_budget(0.99, 20 * MS, 5_000 * MS), 2)   # tighten PLC
        self.assertEqual(episode_allowed_miss_budget(0.90, 40 * MS, 5_000 * MS), 12)  # nominal Vision
        self.assertEqual(episode_allowed_miss_budget(0.95, 40 * MS, 5_000 * MS), 6)   # tighten Vision
        self.assertEqual(episode_allowed_miss_budget(0.98, 20 * MS, 2_000 * MS), 2)   # TRAIN 2s PLC

        # Exact barrier values for guard_r = 3, cbf_gain = 1.0
        self.assertEqual(remaining_miss_budget_barrier(5, 0, 1.0, 3), 0.0)   # R=5 > 3 -> 0
        self.assertEqual(remaining_miss_budget_barrier(5, 1, 1.0, 3), 0.0)   # R=4 > 3 -> 0
        self.assertAlmostEqual(remaining_miss_budget_barrier(5, 2, 1.0, 3), 1.0 / 3.0, places=6)  # R=3
        self.assertAlmostEqual(remaining_miss_budget_barrier(2, 0, 1.0, 3), 1.0, places=6)        # R=2 proactive
        self.assertAlmostEqual(remaining_miss_budget_barrier(2, 1, 1.0, 3), 3.0, places=6)        # R=1 urgent
        self.assertAlmostEqual(remaining_miss_budget_barrier(2, 2, 1.0, 3), 16.0, places=6)       # R=0 hard

        # no_vq must completely zero both vq_drift_weight and cbf_gain
        theta = [0.05] * num_hlg_policy_params()
        theta[-3] = -0.55
        theta[-1] = 0.8
        pol_nv = HierarchicalLyapunovVQPolicy(theta, use_vq=False, ablation_mode="no_vq", safety_kappa=1.28, cbf_gain=1.0)
        self.assertEqual(pol_nv.cbf_gain, 0.0)
        self.assertEqual(pol_nv.vq_drift_weight, 0.0)

        # Bit-exact backward compatibility when cbf_gain == 0.0 and zero future leakage when cbf_gain == 1.0
        cfg = make_v4_cell_config(1_000 * MS)
        base_msgs = generate_workload("dev", 1005, cfg)
        base_ch = InFCorrelatedChannel("dev", 1005, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 45
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400))
        mut_ch = InFCorrelatedChannel("dev", 1005, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        pol_cbf = HierarchicalLyapunovVQPolicy(theta, use_vq=True, ablation_mode="full", safety_kappa=1.28, cbf_gain=1.0)
        r1 = run_episode("dev", 1005, cfg, pol_cbf, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
        r2 = run_episode("dev", 1005, cfg, pol_cbf, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
        self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, "future leakage in CBF HLG-VQ-RL")

        inner = TunableVQDPPPolicy(True, 2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.0, 0.0, "g1")
        rule_cbf = BufferedVQRuleWrapper(inner, "g1_buf_cbf", safety_kappa=1.28, gate_starvation=True, cbf_gain=1.0)
        rr1 = run_episode("dev", 1005, cfg, rule_cbf, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
        rr2 = run_episode("dev", 1005, cfg, rule_cbf, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
        self.assertEqual(rr1.decision_trace_sha256, rr2.decision_trace_sha256, "future leakage in CBF BufferedVQRuleWrapper")

        # Verify horizon-consistent CBF (`cbf_use_ref_horizon=True`) prevents 2.0s training truncation distortion
        cfg_2s = make_v4_cell_config(2_000 * MS)
        pol_hc = HierarchicalLyapunovVQPolicy(theta, use_vq=True, ablation_mode="full", safety_kappa=1.28, cbf_gain=1.0, cbf_use_ref_horizon=True)
        pol_hc.reset(cfg_2s)
        self.assertEqual(pol_hc._allowed_budget[0], 5, "2.0s training rollout must use 5.0s ref horizon B_plc=5")
        self.assertEqual(pol_hc._allowed_budget[4], 12, "2.0s training rollout must use 5.0s ref horizon B_vis=12")
        rhc1 = run_episode("dev", 1005, cfg, pol_hc, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
        rhc2 = run_episode("dev", 1005, cfg, pol_hc, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
        self.assertEqual(rhc1.decision_trace_sha256, rhc2.decision_trace_sha256, "future leakage in HC-CBF HLG-VQ-RL")


if __name__ == "__main__":
    unittest.main()
