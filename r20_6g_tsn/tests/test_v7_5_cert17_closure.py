"""Unit Tests for `v7.5` Virgin Blind Confirmation (`CERT17`) & Red-Team S0/S1/S2 Closure (`allow_cert=False`)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import (
    _run_episode_indep_eesm_v75,
    compute_parametric_harq_slack_timing_model,
    detect_generalization_boundaries,
    freeze_v75_cert17_protocol,
    paired_dual_stats_v75,
    verify_all_301_prior_locks_untouched,
    verify_v75_pre_exec_hashes,
)


class TestV75Cert17AndRedTeamClosure(unittest.TestCase):
    def test_01_all_301_prior_locks_intact(self) -> None:
        locks = verify_all_301_prior_locks_untouched()
        self.assertEqual(locks["total"], 301)
        self.assertEqual(locks["v7_4"], 10)

    def test_02_parametric_harq_slack_timing_derivation_and_boundaries(self) -> None:
        m = compute_parametric_harq_slack_timing_model()
        self.assertEqual(m["kappa_u0_batches"], 1)
        self.assertEqual(m["kappa_u1_batches"], 2)
        self.assertAlmostEqual(m["u0_1retx_survival_lower_ms"], 9.60, places=3)
        self.assertAlmostEqual(m["u1_1retx_gate_open_lower_ms"], 14.60, places=3)
        self.assertAlmostEqual(m["u1_1retx_gate_close_upper_ms"], 14.92, places=3)
        self.assertLess(m["aligned_plc_rem_at_cut_ms"], m["u1_1retx_gate_open_lower_ms"])
        self.assertGreater(m["aligned_vision_rem_at_cut_ms"][2], m["u1_1retx_gate_close_upper_ms"])
        self.assertGreaterEqual(len(m["scope_and_limitations"]), 3)

    def test_03_dual_bootstrap_and_sign_p_with_holm_m5(self) -> None:
        # 10-seed stochastic arm vs 1-seed deterministic rule (`n_seeds_b` stays 1, not inflated to 10)
        mat_a = [[0.75 + 0.002 * s + 0.001 * e for e in range(16)] for s in range(10)]
        mat_b_det = [[0.62 + 0.001 * e for e in range(16)]]
        st = paired_dual_stats_v75(mat_a, mat_b_det, n_boot=500, seed=42)
        self.assertEqual(st["n_seeds_a"], 10)
        self.assertEqual(st["n_seeds_b"], 1)
        self.assertGreater(st["mean_diff"], 0.12)
        self.assertNotEqual(st["exact_sign_p_fmt"], "0.0")

        fam = {f"H{i}": dict(st) for i in range(1, 6)}
        _apply_holm_inplace(fam, n_boot=500)
        for h in fam.values():
            self.assertTrue(h["sig_holm_005"])
            self.assertIn("p_holm_str", h)

    def test_04_pre_lock_modification_guard_catches_1byte_edit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_tau = td_p / "tau.json"
            fake_tau.write_text('{"ok": true}\n', encoding="utf-8")
            prot = td_p / "PROT.md"
            freeze_v75_cert17_protocol(protocol_path=prot, tau_sens_path=fake_tau, smoke_mode=True)
            sha_ok = verify_v75_pre_exec_hashes(protocol_path=prot, tau_sens_path=fake_tau)
            self.assertEqual(len(sha_ok), 64)
            # Mutate 1 byte after lock -> must raise RuntimeError!
            fake_tau.write_text('{"ok": false}\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_v75_pre_exec_hashes(protocol_path=prot, tau_sens_path=fake_tau)

    def test_05_programmatic_s0_2_boundary_detector(self) -> None:
        mock_gen = {
            "congested_32ue": {
                "HARQSlack_225p_VQ_Backstop": {"sla": {"mean": 0.997}, "async_timely": {"mean": 0.835}},
                "LinearIdx_CEM_40p_Backstop": {"sla": {"mean": 0.986}, "async_timely": {"mean": 0.822}},
                "FixedPLCPrio_PureVQDPP": {"sla": {"mean": 1.0}, "async_timely": {"mean": 0.793}},
            },
            "scale_32ue": {
                "HARQSlack_225p_VQ_Backstop": {"sla": {"mean": 0.998}, "async_timely": {"mean": 0.929}},
                "LinearIdx_CEM_40p_Backstop": {"sla": {"mean": 0.991}, "async_timely": {"mean": 0.949}},
                "FixedPLCPrio_PureVQDPP": {"sla": {"mean": 1.0}, "async_timely": {"mean": 0.945}},
            },
            "multicell_ici_surge": {
                "HARQSlack_225p_VQ_Backstop": {"sla": {"mean": 0.936}, "async_timely": {"mean": 0.662}},
                "LinearIdx_CEM_40p_Backstop": {"sla": {"mean": 0.880}, "async_timely": {"mean": 0.632}},
                "FixedPLCPrio_PureVQDPP": {"sla": {"mean": 0.953}, "async_timely": {"mean": 0.524}},
            },
        }
        bnd = detect_generalization_boundaries(mock_gen)
        self.assertFalse(bnd["universal_dominance_across_all_regimes"])
        self.assertEqual(len(bnd["scenarios_where_baseline_sla_exceeds_proposed"]), 1)
        self.assertEqual(bnd["scenarios_where_baseline_sla_exceeds_proposed"][0]["scenario"], "multicell_ici_surge")
        self.assertGreaterEqual(len(bnd["scenarios_where_feasible_baseline_async_exceeds_proposed"]), 2)

    def test_06_indep_eesm_v75_wrapper_supports_allow_cert_flag(self) -> None:
        from r20_6g_tsn.hetero_vq.config import SeedSplitConfig
        from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
        from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel

        # Remap `cert_episodes=(0, 2)` on a synthetic SeedSplitConfig so we test `split='cert', allow_cert=True`
        # at ep=0 (a TRAIN index!) without touching real `cert[2000..3000)`!
        mock_sc = SeedSplitConfig(train_episodes=(0, 1000), dev_episodes=(1000, 2000), cert_episodes=(0, 2))
        cfg_e, ch_e = make_indep_eesm_cfg_and_channel("eesm_nom", "train", 0)
        res = _run_episode_indep_eesm_v75("cert", 0, cfg_e, CGType1PFBaseline("cg"), mock_sc, ch_e, allow_cert=True)
        self.assertGreater(res.total_messages, 0)


if __name__ == "__main__":
    unittest.main()
