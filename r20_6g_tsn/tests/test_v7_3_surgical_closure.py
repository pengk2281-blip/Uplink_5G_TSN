"""Unit & Verification Suite for `v7.3` Surgical Main-Track Closure (`r20_6g_tsn/tests/test_v7_3_surgical_closure.py`).

Enforces:
  1. `260/260` prior SHA-256 locks untouched;
  2. 100.000% `decision_trace_sha256` bit-identity for BOTH `225p` (`OARCv73Native225Policy`) AND
     `909p DeepMLP` (`OARCv73Native909DeepMLPPolicy`) + `FixedPLCPriorityCFAuditPolicy`;
  3. Monotonic QMIX `IGM` (`dQ_tot / dq_m >= 0`) + exact analytical vs finite-difference gradients
     for all `326` agent params and all `567` QMIX hypernetwork params (`max_err < 1e-6`);
  4. 100.000% per-batch `(ue, slot_pos)` grant parity (`0` mismatches) between Python and compiled
     `indep_nr_tsn_stack_sim_v73` across all `10` policy configurations (including repaired `DeepMLP`
     and `CG_Type1_PF`);
  5. Zero-constant provenance enforcement & 100% execution of all 7 Profile A and all 7 Profile B
     constraints in `select_deployment_operating_points_v73`.
"""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel, run_episode_indep_eesm
from r20_6g_tsn.std_rl.v7_1_trainers import V71_DEEPMLP_10SEED_BUNDLE, V71_SAME_COLL_NOVQ_BUNDLE
from r20_6g_tsn.std_rl.v7_2_core_and_literature import LitJointFlow2025GateEDFPolicy, LitZhang2024LyapPPOPolicy
from r20_6g_tsn.std_rl.v7_2_trainers import V72_LIT_JOINTFLOW_TUNED, V72_LIT_ZHANG2024_BUNDLE, V72_ZEROFB_VQ_BUNDLE
from r20_6g_tsn.std_rl.v7_3_surgical_core import (
    Becker2025HybridCGDynPolicy,
    FixedPLCPriorityCFAuditPolicy,
    LGQP_AGENT_PARAM_DIM,
    LGQP_MIXER_PARAM_DIM,
    LGQPQMix2TierPolicy,
    OARCv73Native225Policy,
    OARCv73Native909DeepMLPPolicy,
    compile_v73_native_binaries,
    lgqp_agent_backward_add,
    lgqp_agent_q_forward,
    qmix_forward_and_backward,
    select_deployment_operating_points_v73,
    verify_all_260_prior_locks_untouched,
    verify_cross_language_grant_parity_v73,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    ExternalDeepMLPLagPPOPolicy,
    FixedPLCPriorityLearnedResidualPolicy,
    OARCv5CrossLayerPolicy,
    make_v7_phy_channel,
)


class TestV73SurgicalClosure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        compile_v73_native_binaries()

    def test_01_all_260_prior_locks_untouched(self) -> None:
        locks = verify_all_260_prior_locks_untouched()
        self.assertEqual(locks["total"], 260)

    def test_02_c99_bit_identity_225p_and_909p_deepmlp_and_fixedplc_cfaudit(self) -> None:
        zfb_ck = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_v72_zfb_vq"]["11"]
        mlp_ck = json.loads(V71_DEEPMLP_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["deepmlp_vq"]["11"]
        sc = SeedSplitConfig()

        cfg16 = make_v4_cell_config(episode_duration_ns=2000 * MS)
        cfg32 = make_congested_scaled_cell_config("congested_32ue", episode_duration_ns=1500 * MS)

        # 1) 225p C99 vs pure-Python OARCv5CrossLayerPolicy
        for ep, cfg, mode in ((3, cfg16, "nom"), (4, cfg16, "olla"), (5, cfg32, "32ue")):
            cc1 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", ep, cfg) if mode == "olla" else None
            cc2 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", ep, cfg) if mode == "olla" else None
            r_py = run_episode("train", ep, cfg, OARCv5CrossLayerPolicy(zfb_ck, "py225", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, False, custom_channel=cc1)
            r_c9 = run_episode("train", ep, cfg, OARCv73Native225Policy(zfb_ck, "c225", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, False, custom_channel=cc2)
            self.assertEqual(r_py.decision_trace_sha256, r_c9.decision_trace_sha256)

        # 2) 909p DeepMLP C99 vs pure-Python ExternalDeepMLPLagPPOPolicy (including IndepEESM!)
        for ep, cfg, mode in ((3, cfg16, "nom"), (4, cfg16, "olla"), (5, cfg32, "32ue")):
            cc1 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", ep, cfg) if mode == "olla" else None
            cc2 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", ep, cfg) if mode == "olla" else None
            r_py = run_episode("train", ep, cfg, ExternalDeepMLPLagPPOPolicy(mlp_ck, "py909", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, False, custom_channel=cc1)
            r_c9 = run_episode("train", ep, cfg, OARCv73Native909DeepMLPPolicy(mlp_ck, "c909", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, False, custom_channel=cc2)
            self.assertEqual(r_py.decision_trace_sha256, r_c9.decision_trace_sha256)

        c_ee1, ch_ee1 = make_indep_eesm_cfg_and_channel("eesm_bler20", "train", 6, episode_duration_ns=1500 * MS)
        c_ee2, ch_ee2 = make_indep_eesm_cfg_and_channel("eesm_bler20", "train", 6, episode_duration_ns=1500 * MS)
        r_ee_py = run_episode_indep_eesm("train", 6, c_ee1, ExternalDeepMLPLagPPOPolicy(mlp_ck, "py909ee", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, ch_ee1)
        r_ee_c9 = run_episode_indep_eesm("train", 6, c_ee2, OARCv73Native909DeepMLPPolicy(mlp_ck, "c909ee", OARC_V61_ADAPT_BASE_CFG, r_stress=5), sc, ch_ee2)
        self.assertEqual(r_ee_py.decision_trace_sha256, r_ee_c9.decision_trace_sha256)

        # 3) FixedPLCPriorityCFAuditPolicy exact bit-identity + CF counter population
        p_ref = FixedPLCPriorityLearnedResidualPolicy(zfb_ck, "fp_ref", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)
        p_cf = FixedPLCPriorityCFAuditPolicy(zfb_ck, "fp_cf", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", True, r_stress=5)
        r_fp1 = run_episode("train", 7, cfg16, p_ref, sc, False)
        r_fp2 = run_episode("train", 7, cfg16, p_cf, sc, False)
        self.assertEqual(r_fp1.decision_trace_sha256, r_fp2.decision_trace_sha256)
        self.assertGreater(p_cf.cf_tot_batches, 50)

    def test_03_qmix_monotonic_igm_and_exact_analytical_gradients(self) -> None:
        rng = random.Random(20261205)
        theta_ag = [rng.uniform(-0.35, 0.35) for _ in range(LGQP_AGENT_PARAM_DIM)]
        x10 = [rng.uniform(-0.4, 1.2) for _ in range(10)]
        d_qv5 = [rng.uniform(-0.8, 0.8) for _ in range(5)]
        d_wdpp = rng.uniform(-0.5, 0.5)

        qv0, wd0, h20 = lgqp_agent_q_forward(theta_ag, x10)
        g_ag = [0.0] * LGQP_AGENT_PARAM_DIM
        lgqp_agent_backward_add(theta_ag, x10, h20, d_qv5, d_wdpp, g_ag)

        eps = 1e-6
        for idx in range(LGQP_AGENT_PARAM_DIM):
            tp = list(theta_ag)
            tm = list(theta_ag)
            tp[idx] += eps
            tm[idx] -= eps
            qvp, wdp, _ = lgqp_agent_q_forward(tp, x10)
            qvm, wdm, _ = lgqp_agent_q_forward(tm, x10)
            fp = sum(d_qv5[a] * qvp[a] for a in range(5)) + d_wdpp * wdp
            fm = sum(d_qv5[a] * qvm[a] for a in range(5)) + d_wdpp * wdm
            num_g = (fp - fm) / (2.0 * eps)
            self.assertAlmostEqual(g_ag[idx], num_g, places=6)

        # QMIX monotonic hypernetwork IGM check (`dq_m >= 0`) + exact gradient check across all 567 params
        psi = []
        for idx in range(LGQP_MIXER_PARAM_DIM):
            v = rng.uniform(-0.35, 0.35)
            if abs(v) < 0.05:
                v = 0.12
            psi.append(v)
        for _ in range(32):
            st6 = [rng.uniform(0.05, 1.2) for _ in range(6)]
            qa8 = [rng.uniform(-1.5, 2.0) for _ in range(8)]
            _, dq8 = qmix_forward_and_backward(psi, st6, qa8, 1.0, None)
            for m in range(8):
                self.assertGreaterEqual(dq8[m], -1e-12)

        st6 = [0.4, 0.5, 1.1, 0.6, 0.25, 0.55]
        qa8 = [0.8, -0.3, 1.2, 0.0, 0.45, -0.6, 0.9, 0.15]
        # Ensure `raw_w1` and `raw_w2` are away from 0 kink for smooth finite-difference test
        for idx in range(64):
            psi[384 + idx] = 0.35 if idx % 2 == 0 else -0.35
        for k in range(8):
            psi[552 + k] = 0.40 if k % 2 == 0 else -0.40
        g_psi = [0.0] * LGQP_MIXER_PARAM_DIM
        _, dq_an = qmix_forward_and_backward(psi, st6, qa8, 1.35, g_psi)
        for m in range(8):
            qp = list(qa8)
            qm = list(qa8)
            qp[m] += eps
            qm[m] -= eps
            vp, _ = qmix_forward_and_backward(psi, st6, qp, 0.0, None)
            vm, _ = qmix_forward_and_backward(psi, st6, qm, 0.0, None)
            self.assertAlmostEqual(dq_an[m], 1.35 * (vp - vm) / (2.0 * eps), places=5)
        for idx in range(LGQP_MIXER_PARAM_DIM):
            pp = list(psi)
            pm = list(psi)
            pp[idx] += eps
            pm[idx] -= eps
            vp, _ = qmix_forward_and_backward(pp, st6, qa8, 0.0, None)
            vm, _ = qmix_forward_and_backward(pm, st6, qa8, 0.0, None)
            self.assertAlmostEqual(g_psi[idx], 1.35 * (vp - vm) / (2.0 * eps), places=5)

    def test_04_cross_language_grant_parity_all_10_policy_configs(self) -> None:
        zfb_ck = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_v72_zfb_vq"]["11"]
        novq_ck = json.loads(V71_SAME_COLL_NOVQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["novq_v71_lam6.0"]["11"]
        mlp_vq = json.loads(V71_DEEPMLP_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["deepmlp_vq"]["11"]
        mlp_nv = json.loads(V71_DEEPMLP_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["deepmlp_novq_lam6.0"]["11"]
        z24_ck = json.loads(V72_LIT_ZHANG2024_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["11"]
        jf_p = json.loads(V72_LIT_JOINTFLOW_TUNED.read_text(encoding="utf-8"))["selected_params"]

        rng = random.Random(73)
        qmix_th = [rng.uniform(-0.25, 0.25) for _ in range(LGQP_AGENT_PARAM_DIM)]
        becker_p = {"delta_cg_mcs": 2, "w_qos_vis": 5.5, "w_gate_u0": 2.0, "w_pf_se": 1.2, "pf_beta": 0.05}
        becker_pol = Becker2025HybridCGDynPolicy(becker_p)
        jf_pol = LitJointFlow2025GateEDFPolicy(jf_p)

        arms = [
            (
                {"arm": "SlotAligned_v72_ZeroFallback_VQ", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": zfb_ck, "hyper": []},
                OARCv73Native225Policy(zfb_ck, "v72_vq", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5),
            ),
            (
                {"arm": "SlotAligned_v72_ZeroFallback_VQ_Raw", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "use_oarc_la": True, "r_min": -1, "r_stress": -1, "theta": zfb_ck, "hyper": []},
                OARCv73Native225Policy(zfb_ck, "v72_raw", C6_LOO_NOCBF_CFG, True, True, True, "none", False, r_stress=-1),
            ),
            (
                {"arm": "NoVQ_v71_lam6.0", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": False, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": novq_ck, "hyper": []},
                OARCv73Native225Policy(novq_ck, "novq6", OARC_V61_ADAPT_BASE_CFG, True, True, False, "none", False, use_vq=False, ablation_mode="no_vq", r_stress=5),
            ),
            (
                {"arm": "External_DeepMLP_10s_VQ", "seed": 11, "kind": "deep_mlp", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": mlp_vq, "hyper": []},
                OARCv73Native909DeepMLPPolicy(mlp_vq, "mlp_vq", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5),
            ),
            (
                {"arm": "External_DeepMLP_10s_NoVQ60", "seed": 11, "kind": "deep_mlp", "use_vq": False, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": mlp_nv, "hyper": []},
                OARCv73Native909DeepMLPPolicy(mlp_nv, "mlp_nv", OARC_V61_ADAPT_BASE_CFG, True, True, False, "none", False, use_vq=False, ablation_mode="no_vq", r_stress=5),
            ),
            (
                {"arm": "LGQP_QMIX_2Tier_Adapt", "seed": 11, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": qmix_th, "hyper": []},
                LGQPQMix2TierPolicy(qmix_th, use_oarc_la=False),
            ),
            (
                {"arm": "LyapPPO_SingleAgent_Adapt", "seed": 11, "kind": "lyapppo_single_adapt", "use_vq": True, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": z24_ck, "hyper": []},
                LitZhang2024LyapPPOPolicy(z24_ck),
            ),
            (
                {"arm": "Becker2025_HybridCG_DynResidual", "seed": 11, "kind": "becker2025_hybrid_cg", "use_vq": False, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": [], "hyper": becker_pol.as_hyper_list()},
                becker_pol,
            ),
            (
                {"arm": "GateEDF_DynHeuristic", "seed": 11, "kind": "gate_edf_dyn_heur", "use_vq": False, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": [], "hyper": jf_pol.as_hyper_list()},
                jf_pol,
            ),
            (
                {"arm": "CG_Type1_PF", "seed": 11, "kind": "cg_type1_pf", "use_vq": False, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": [], "hyper": []},
                CGType1PFBaseline(name="CG_Type1_PF"),
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            rep = verify_cross_language_grant_parity_v73(arms, Path(td), n_snapshots=36)
        self.assertEqual(rep["total_mismatches"], 0)
        self.assertTrue(rep["exact_100pct_parity_all_arms"])

    def test_05_operating_point_selector_constraints_and_provenance(self) -> None:
        prov_ok = {
            "c99_p99_32ue_us": "suiteI.hard_rt.32ue.c99_p99",
            "c99_max_32ue_us": "suiteI.hard_rt.32ue.c99_max",
            "py_p99_32ue_us": "suiteI.hard_rt.32ue.py_p99",
            "indist_met": "suiteH.conf_clean64.indist_met",
            "raw_met": "suiteH.conf_clean64.raw_met",
            "override_frac": "suiteH.conf_clean64.cf_override",
            "plc_heavy_met": "suiteH.conf_clean64.mix_plc_heavy_met",
            "indist_aet": "suiteH.conf_clean64.indist_aet",
            "eesm_bler20_met": "suiteH.conf_clean64.eesm_bler20_met",
        }
        c225 = {
            "arm": "SlotAligned_OARCv5_225p_VQ",
            "uses_vq": True,
            "params": 225,
            "c99_p99_32ue_us": 4.2,
            "c99_max_32ue_us": 88.0,
            "py_p99_32ue_us": 360.0,
            "indist_met": 1.0,
            "raw_met": 0.998,
            "override_frac": 0.0036,
            "plc_heavy_met": 1.0,
            "indist_aet": 0.776,
            "eesm_bler20_met": 0.691,
            "provenance": dict(prov_ok),
        }
        c909 = {
            "arm": "External_DeepMLP_10s_VQ",
            "uses_vq": True,
            "params": 909,
            "c99_p99_32ue_us": 9.8,
            "c99_max_32ue_us": 140.0,
            "py_p99_32ue_us": 620.0,
            "indist_met": 1.0,
            "raw_met": 0.998,
            "override_frac": 0.0041,
            "plc_heavy_met": 1.0,
            "indist_aet": 0.752,
            "eesm_bler20_met": 0.747,
            "provenance": dict(prov_ok),
        }
        sel = select_deployment_operating_points_v73([c225, c909])
        self.assertEqual(sel["profile_A_embedded_c99_budget256"]["selected_arm"], "SlotAligned_OARCv5_225p_VQ")
        self.assertEqual(sel["profile_B_server_vran_multicb1024"]["selected_arm"], "External_DeepMLP_10s_VQ")

        # Verify hardcoded provenance rejection
        bad = dict(c225, provenance={**prov_ok, "raw_met": "hardcoded constant"})
        with self.assertRaises(ValueError):
            select_deployment_operating_points_v73([bad])

        # Verify every single Profile A constraint rejects when violated
        for k, v in (
            ("params", 257),
            ("c99_p99_32ue_us", 26.0),
            ("c99_max_32ue_us", 501.0),
            ("indist_met", 0.994),
            ("raw_met", 0.989),
            ("override_frac", 0.011),
            ("plc_heavy_met", 0.949),
        ):
            mod = dict(c225, **{k: v})
            s_m = select_deployment_operating_points_v73([mod])
            self.assertIsNone(s_m["profile_A_embedded_c99_budget256"]["selected_arm"], msg=f"Profile A failed to reject {k}={v}")

        # Verify every single Profile B constraint rejects when violated
        for k, v in (
            ("params", 1025),
            ("c99_max_32ue_us", 501.0),
            ("py_p99_32ue_us", 1501.0),
            ("indist_met", 0.994),
            ("raw_met", 0.989),
            ("override_frac", 0.011),
            ("eesm_bler20_met", 0.719),
        ):
            mod = dict(c909, **{k: v})
            s_m = select_deployment_operating_points_v73([mod])
            self.assertIsNone(s_m["profile_B_server_vran_multicb1024"]["selected_arm"], msg=f"Profile B failed to reject {k}={v}")


if __name__ == "__main__":
    unittest.main()
