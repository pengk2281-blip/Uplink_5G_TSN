"""Unit & Invariant Tests for `v7.2` Final ICC/GLOBECOM Main-Track Closure:
  1. `test_01_all_241_prior_locks_untouched`: Verifies all 241 frozen files across v4..v7.1.
  2. `test_02_native_c99_dll_bit_exact_and_wcet`: Verifies 100.000% `decision_trace_sha256` bit-identity
     between `OARCv5NativeCKernelPolicy` (`oarc_v5_native_kernel.dll`) and `OARCv5CrossLayerPolicy`
     across 16-UE & 32-UE Nominal, Drift, OLLA-Shock, and EESM regimes + `< 500 us` MAX C99 latency.
  3. `test_03_published_zhang2024_and_jointflow2025`: Finite-difference gradient check (`< 1e-6`) for
     `LitZhang2024LyapPPOPolicy` (`604` params) + causal execution of `LitJointFlow2025GateEDFPolicy`.
  4. `test_04_standalone_cpp17_nr_tsn_protocol_stack`: Deterministic end-to-end execution & physical
     invariants of compiled `indep_nr_tsn_stack_sim.exe` across 16-UE and 32-UE regimes.
  5. `test_05_operating_point_selector_and_eesm_calibration`: Verifies constrained operating-point
     selection rule (`S1-9`) and flat-AWGN 10%-BLER consistency of parameterized EESM/CB-BLER.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import (
    V71_OUT_DIR,
    make_indep_eesm_cfg_and_channel,
    run_episode_indep_eesm,
)
from r20_6g_tsn.std_rl.v7_2_core_and_literature import (
    LIT_ZHANG2024_PARAM_DIM,
    LitJointFlow2025GateEDFPolicy,
    LitZhang2024LyapPPOPolicy,
    OARCv5NativeCKernelPolicy,
    compile_v72_native_binaries,
    compute_eesm_bler20_feasibility_and_calibration_audit,
    load_oarc_v5_c99_dll,
    run_standalone_cpp17_stack,
    select_deployment_operating_points,
    verify_all_241_prior_locks_untouched,
    zhang2024_mlp_forward,
    zhang2024_mlp_forward_and_backprop,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    OARCv5CrossLayerPolicy,
    V7_OUT_DIR,
    make_v7_phy_channel,
)


class TestV72FinalClosure(unittest.TestCase):
    def test_01_all_241_prior_locks_untouched(self) -> None:
        res = verify_all_241_prior_locks_untouched()
        self.assertEqual(res["total"], 241)
        self.assertEqual(res["v71_maintrack"], 14)

    def test_02_native_c99_dll_bit_exact_and_wcet(self) -> None:
        compile_v72_native_binaries()
        lib = load_oarc_v5_c99_dll()
        self.assertLessEqual(lib.oarc_v5_sizeof_ctx(), 2048)
        self.assertLessEqual(lib.oarc_v5_analytical_wcop(16, 4), 16000)
        self.assertLessEqual(lib.oarc_v5_analytical_wcop(32, 8), 35000)

        b_v7 = json.loads((V7_OUT_DIR / "v7_flagship_and_2x2_shield_select_bundle.json").read_text(encoding="utf-8"))
        b_nv = json.loads((V71_OUT_DIR / "v71_same_collector_novq_lam6_lam8_10seeds.json").read_text(encoding="utf-8"))
        th_vq = b_v7["checkpoints"]["noshield_rawsel"]["11"]
        th_nv = b_nv["checkpoints"]["novq_v71_lam6.0"]["11"]
        seed_cfg = SeedSplitConfig()

        # 1) 16-UE Nominal (`VQ` and `NoVQ`)
        cfg16 = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        for use_vq, th in ((True, th_vq), (False, th_nv)):
            p_ref = OARCv5CrossLayerPolicy(th, use_vq=use_vq)
            p_c99 = OARCv5NativeCKernelPolicy(th, use_vq=use_vq, capture_c99_replay=True)
            r_ref = run_episode("train", 0, cfg16, p_ref, seed_cfg, False)
            r_c99 = run_episode("train", 0, cfg16, p_c99, seed_cfg, False)
            self.assertEqual(r_ref.decision_trace_sha256, r_c99.decision_trace_sha256)
            self.assertAlmostEqual(r_ref.overall_timely_rate, r_c99.overall_timely_rate, places=12)

        # 2) 16-UE Drift-Surge + OLLA-Shock + EESM + 32-UE Congested
        cm, cc = build_v4_drift_surge_episode("train", 1, cfg16)
        r_d_ref = run_episode("train", 1, cfg16, OARCv5CrossLayerPolicy(th_vq, use_vq=True), seed_cfg, False, custom_messages=cm, custom_channel=cc)
        cm2, cc2 = build_v4_drift_surge_episode("train", 1, cfg16)
        r_d_c99 = run_episode("train", 1, cfg16, OARCv5NativeCKernelPolicy(th_vq, use_vq=True), seed_cfg, False, custom_messages=cm2, custom_channel=cc2)
        self.assertEqual(r_d_ref.decision_trace_sha256, r_d_c99.decision_trace_sha256)

        ch_olla1 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", 2, cfg16)
        ch_olla2 = make_v7_phy_channel("phy_sinr_bler_olla_shock", "train", 2, cfg16)
        r_o_ref = run_episode("train", 2, cfg16, OARCv5CrossLayerPolicy(th_vq, use_vq=True), seed_cfg, False, custom_channel=ch_olla1)
        r_o_c99 = run_episode("train", 2, cfg16, OARCv5NativeCKernelPolicy(th_vq, use_vq=True), seed_cfg, False, custom_channel=ch_olla2)
        self.assertEqual(r_o_ref.decision_trace_sha256, r_o_c99.decision_trace_sha256)

        cfg_e1, ch_e1 = make_indep_eesm_cfg_and_channel("eesm_nom", "train", 3)
        cfg_e2, ch_e2 = make_indep_eesm_cfg_and_channel("eesm_nom", "train", 3)
        r_e_ref = run_episode_indep_eesm("train", 3, cfg_e1, OARCv5CrossLayerPolicy(th_vq, use_vq=True), seed_cfg, ch_e1)
        r_e_c99 = run_episode_indep_eesm("train", 3, cfg_e2, OARCv5NativeCKernelPolicy(th_vq, use_vq=True), seed_cfg, ch_e2)
        self.assertEqual(r_e_ref.decision_trace_sha256, r_e_c99.decision_trace_sha256)

        cfg32 = make_congested_scaled_cell_config("congested_32ue", episode_duration_ns=5_000 * MS)
        p32_ref = OARCv5CrossLayerPolicy(th_vq, use_vq=True)
        p32_c99 = OARCv5NativeCKernelPolicy(th_vq, use_vq=True, capture_c99_replay=True)
        r32_ref = run_episode("train", 4, cfg32, p32_ref, seed_cfg, False)
        r32_c99 = run_episode("train", 4, cfg32, p32_c99, seed_cfg, False)
        self.assertEqual(r32_ref.decision_trace_sha256, r32_c99.decision_trace_sha256)

        lat32_us = p32_c99.run_pure_c99_replay_benchmark()
        self.assertEqual(len(lat32_us), 1020)
        self.assertLess(max(lat32_us), 500.0)

    def test_03_published_zhang2024_and_jointflow2025(self) -> None:
        theta = [0.09 * keyed_normal("test_z24", 0, "w", i) for i in range(LIT_ZHANG2024_PARAM_DIM)]
        x = [1.0, 0.0, 0.0, 0.42, 0.55, 0.36, 1.0, 0.85, 0.0, 0.75]
        dl = [0.65, -0.40, 0.25]
        dw = 0.33
        g_ana = [0.0] * LIT_ZHANG2024_PARAM_DIM
        zhang2024_mlp_forward_and_backprop(theta, x, dl, dw, g_ana)

        eps = 1e-6
        for idx in (0, 17, 240, 275, 553, 565, 600, 602, 603):
            tp = list(theta)
            tm = list(theta)
            tp[idx] += eps
            tm[idx] -= eps
            op = zhang2024_mlp_forward(tp, x)
            om = zhang2024_mlp_forward(tm, x)
            fp = dl[0] * op[0] + dl[1] * op[1] + dl[2] * op[2] + dw * op[3]
            fm = dl[0] * om[0] + dl[1] * om[1] + dl[2] * om[2] + dw * om[3]
            g_num = (fp - fm) / (2.0 * eps)
            self.assertAlmostEqual(g_ana[idx], g_num, places=6)

        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        seed_cfg = SeedSplitConfig()
        r_z = run_episode("train", 5, cfg, LitZhang2024LyapPPOPolicy(theta), seed_cfg, False)
        r_j = run_episode("train", 5, cfg, LitJointFlow2025GateEDFPolicy(), seed_cfg, False)
        self.assertTrue(0.0 <= r_z.overall_timely_rate <= 1.0)
        self.assertTrue(0.0 <= r_j.overall_timely_rate <= 1.0)
        self.assertGreater(r_j.class_timely_rate["motion_plc"], 0.90)

    def test_04_standalone_cpp17_nr_tsn_protocol_stack(self) -> None:
        b_v7 = json.loads((V7_OUT_DIR / "v7_flagship_and_2x2_shield_select_bundle.json").read_text(encoding="utf-8"))
        b_nv = json.loads((V71_OUT_DIR / "v71_same_collector_novq_lam6_lam8_10seeds.json").read_text(encoding="utf-8"))
        specs = [
            {
                "arm": "SlotAligned_v7_VQ",
                "seed": 11,
                "kind": "oarc_v5_mlp",
                "use_vq": True,
                "r_min": 3,
                "r_stress": 5,
                "theta": b_v7["checkpoints"]["noshield_rawsel"]["11"],
                "hyper": [],
            },
            {
                "arm": "SameColl_NoVQ6",
                "seed": 11,
                "kind": "oarc_v5_mlp",
                "use_vq": False,
                "r_min": 3,
                "r_stress": 5,
                "theta": b_nv["checkpoints"]["novq_v71_lam6.0"]["11"],
                "hyper": [],
            },
            {
                "arm": "Lit_JointFlow2025_GateEDF",
                "seed": 11,
                "kind": "lit_jointflow2025_gate_edf",
                "use_vq": False,
                "r_min": -1,
                "r_stress": -1,
                "theta": [],
                "hyper": [5.5, 2.2, 0.85, 8.0],
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "cpp_test_out.json"
            out_p2 = Path(td) / "cpp_test_out2.json"
            doc1 = run_standalone_cpp17_stack(specs, out_p, ep_start=0, ep_count=4, regime="cpp_16ue_nom")
            doc2 = run_standalone_cpp17_stack(specs, out_p2, ep_start=0, ep_count=4, regime="cpp_16ue_nom")
            self.assertEqual(doc1["results"], doc2["results"])
            for row in doc1["results"]:
                agg = row["agg"]
                self.assertTrue(0.0 <= agg["met"] <= 1.0)
                self.assertGreater(agg["async"], 0.25)
                self.assertLessEqual(agg["async"], 1.0)
                self.assertTrue(0.0 < agg["prb"] <= 1.0)

    def test_05_operating_point_selector_and_eesm_calibration(self) -> None:
        audit = compute_eesm_bler20_feasibility_and_calibration_audit("train", (0, 1))
        for r in audit["awgn_and_multicb_calibration_table"]:
            # Single-CB 128B has small finite-blocklength dispersion above 10% (~11-13%), 3-CB 1028B is ~2.5-2.8x higher
            self.assertTrue(0.09 <= r["flat_awgn_1cb_128B_tb_bler"] <= 0.16)
            self.assertGreater(r["flat_awgn_3cb_1028B_tb_bler"], r["flat_awgn_1cb_128B_tb_bler"] * 2.0)
            self.assertLess(r["flat_awgn_1cb_harq_attempt2_bler"], r["flat_awgn_1cb_128B_tb_bler"])

        cands = [
            {"arm": "OARCv5_225p_VQ", "uses_vq": True, "params": 225, "py_p99_32ue_us": 316.2, "indist_met": 1.0, "raw_met": 1.0, "override_frac": 0.0056, "plc_heavy_met": 0.967, "indist_aet": 0.7525, "eesm_bler20_met": 0.6906},
            {"arm": "SameColl_NoVQ6", "uses_vq": False, "params": 225, "py_p99_32ue_us": 315.0, "indist_met": 1.0, "raw_met": 0.996, "override_frac": 0.0019, "plc_heavy_met": 0.955, "indist_aet": 0.7010, "eesm_bler20_met": 0.6750},
            {"arm": "Asym_Legacy_VQ", "uses_vq": True, "params": 225, "py_p99_32ue_us": 316.2, "indist_met": 0.992, "raw_met": 0.975, "override_frac": 0.0180, "plc_heavy_met": 0.920, "indist_aet": 0.7843, "eesm_bler20_met": 0.6600},
            {"arm": "FixedPLC_LearnedRes", "uses_vq": True, "params": 225, "py_p99_32ue_us": 325.0, "indist_met": 1.0, "raw_met": 0.998, "override_frac": 0.0040, "plc_heavy_met": 0.8438, "indist_aet": 0.7290, "eesm_bler20_met": 0.6688},
            {"arm": "DeepMLP_909p_VQ", "uses_vq": True, "params": 909, "py_p99_32ue_us": 1265.8, "indist_met": 1.0, "raw_met": 1.0, "override_frac": 0.0030, "plc_heavy_met": 0.968, "indist_aet": 0.7219, "eesm_bler20_met": 0.7469},
        ]
        sel = select_deployment_operating_points(cands)
        self.assertEqual(sel["profile_A_embedded_hard_rt"]["selected_arm"], "OARCv5_225p_VQ")
        self.assertEqual(sel["profile_B_vran_phy_robust"]["selected_arm"], "DeepMLP_909p_VQ")


if __name__ == "__main__":
    unittest.main()
