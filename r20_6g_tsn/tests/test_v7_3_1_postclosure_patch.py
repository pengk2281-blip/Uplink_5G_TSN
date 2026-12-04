"""Unit & Cross-Language Parity Tests for `v7.3.1` Post-Closure Surgical Patch."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel, run_episode_indep_eesm
from r20_6g_tsn.std_rl.v7_1_trainers import V71_DEEPMLP_10SEED_BUNDLE, V71_SAME_COLL_NOVQ_BUNDLE
from r20_6g_tsn.std_rl.v7_2_core_and_literature import LitJointFlow2025GateEDFPolicy, LitZhang2024LyapPPOPolicy
from r20_6g_tsn.std_rl.v7_2_trainers import V72_LIT_JOINTFLOW_TUNED, V72_LIT_ZHANG2024_BUNDLE, V72_ZEROFB_VQ_BUNDLE
from r20_6g_tsn.std_rl.v7_3_1_patch_core import (
    LGQPQMix2TierFullOARCShellPolicy,
    run_standalone_cpp17_stack_v73_1,
    verify_all_279_prior_locks_untouched,
    verify_cross_language_grant_parity_v73_1,
)
from r20_6g_tsn.std_rl.v7_3_surgical_core import (
    Becker2025HybridCGDynPolicy,
    LGQPQMix2TierPolicy,
    OARCv73Native225Policy,
    OARCv73Native909DeepMLPPolicy,
)
from r20_6g_tsn.std_rl.v7_3_trainers import V73_BECKER_10SEED_BUNDLE, V73_QMIX_10SEED_BUNDLE


class TestV731PostClosurePatch(unittest.TestCase):
    def test_01_all_279_prior_locks_untouched(self) -> None:
        locks = verify_all_279_prior_locks_untouched()
        self.assertEqual(locks["total"], 279)

    def test_02_qmix_full_oarc_shell_strictly_non_noop_python_and_eesm(self) -> None:
        qmix_ck = json.loads(V73_QMIX_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["11"]
        sc = SeedSplitConfig()
        base_cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        b20_cfg = replace(base_cfg, channel=replace(base_cfg.channel, bler_init=0.20, min_mcs=5))

        p_adapt = LGQPQMix2TierPolicy(qmix_ck, use_oarc_la=False)
        p_shell = LGQPQMix2TierFullOARCShellPolicy(qmix_ck, record_cf_audit=True, r_stress=5)

        r_adapt = run_episode("train", 3, b20_cfg, p_adapt, sc, False)
        r_shell = run_episode("train", 3, b20_cfg, p_shell, sc, False)
        sr = p_shell.summary_rates()

        # Must NEVER be a no-op (`S0-1`): decision trace differs AND counterfactual override > 0!
        self.assertNotEqual(r_adapt.decision_trace_sha256, r_shell.decision_trace_sha256)
        self.assertGreater(sr["cbf_true_override_frac"], 0.005)

        # Also verify `OARC-LA-VQ` (`set_la_risk_offset`) genuinely changes `IndepEESM` decisions!
        c_ee, ch_ee1 = make_indep_eesm_cfg_and_channel("eesm_olla_shock", "train", 1)
        _, ch_ee2 = make_indep_eesm_cfg_and_channel("eesm_olla_shock", "train", 1)
        r_ee_nola = run_episode_indep_eesm("train", 1, c_ee, LGQPQMix2TierPolicy(qmix_ck, use_oarc_la=False), sc, ch_ee1, allow_cert=False)
        r_ee_shell = run_episode_indep_eesm("train", 1, c_ee, LGQPQMix2TierFullOARCShellPolicy(qmix_ck, r_stress=5), sc, ch_ee2, allow_cert=False)
        self.assertNotEqual(r_ee_nola.decision_trace_sha256, r_ee_shell.decision_trace_sha256)

    def test_03_cpp17_v73_1_repaired_bler20_imp_matches_python_and_eliminates_windup(self) -> None:
        zfb = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_v72_zfb_vq"]["11"]
        specs = [{"arm": "SlotAligned_v72_ZeroFallback_VQ", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": zfb, "hyper": []}]
        with tempfile.TemporaryDirectory() as td:
            doc = run_standalone_cpp17_stack_v73_1(specs, Path(td) / "b20_check.json", ep_start=1400, ep_count=16, regime="cpp_16ue_bler20_imp")
            agg = doc["results"][0]["agg"]
            self.assertGreaterEqual(agg["emp_init_bler"], 0.18)
            self.assertLessEqual(agg["emp_init_bler"], 0.28)
            # Repaired C++17 `cpp_16ue_bler20_imp` eliminates the 0.00% windup bug (`S0-2`) and matches ~70-90%!
            self.assertGreaterEqual(agg["met"], 0.65)

    def test_04_cross_language_grant_parity_all_11_configs_including_full_oarc_shell(self) -> None:
        zfb = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_v72_zfb_vq"]["11"]
        nv6 = json.loads(V71_SAME_COLL_NOVQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["novq_v71_lam6.0"]["11"]
        mlp_vq = json.loads(V71_DEEPMLP_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["deepmlp_vq"]["11"]
        mlp_nv = json.loads(V71_DEEPMLP_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["deepmlp_novq_lam6.0"]["11"]
        qmix = json.loads(V73_QMIX_10SEED_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["11"]
        z24 = json.loads(V72_LIT_ZHANG2024_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["11"]
        beck = json.loads(V73_BECKER_10SEED_BUNDLE.read_text(encoding="utf-8"))["params_by_seed"]["11"]
        jf = json.loads(V72_LIT_JOINTFLOW_TUNED.read_text(encoding="utf-8"))["selected_params"]

        arms = [
            ({"arm": "SlotAligned_v72_ZeroFallback_VQ", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": zfb, "hyper": []}, OARCv73Native225Policy(zfb, "p1", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)),
            ({"arm": "SlotAligned_v72_ZeroFallback_VQ_Raw", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "use_oarc_la": True, "r_min": -1, "r_stress": -1, "theta": zfb, "hyper": []}, OARCv73Native225Policy(zfb, "p2", C6_LOO_NOCBF_CFG, True, True, True, "none", False, r_stress=-1)),
            ({"arm": "NoVQ_v71_lam6.0", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": False, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": nv6, "hyper": []}, OARCv73Native225Policy(nv6, "p3", OARC_V61_ADAPT_BASE_CFG, True, True, False, "none", False, use_vq=False, ablation_mode="no_vq", r_stress=5)),
            ({"arm": "External_DeepMLP_10s_VQ", "seed": 11, "kind": "deep_mlp", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": mlp_vq, "hyper": []}, OARCv73Native909DeepMLPPolicy(mlp_vq, "p4", OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", False, r_stress=5)),
            ({"arm": "External_DeepMLP_10s_NoVQ60", "seed": 11, "kind": "deep_mlp", "use_vq": False, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": mlp_nv, "hyper": []}, OARCv73Native909DeepMLPPolicy(mlp_nv, "p5", OARC_V61_ADAPT_BASE_CFG, True, True, False, "none", False, use_vq=False, ablation_mode="no_vq", r_stress=5)),
            ({"arm": "LGQP_QMIX_2Tier_Adapt", "seed": 11, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": qmix, "hyper": []}, LGQPQMix2TierPolicy(qmix, use_oarc_la=False)),
            ({"arm": "LGQP_QMIX_2Tier_FullOARCShell", "seed": 11, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": qmix, "hyper": []}, LGQPQMix2TierFullOARCShellPolicy(qmix, r_stress=5)),
            ({"arm": "LyapPPO_SingleAgent_Adapt", "seed": 11, "kind": "lyapppo_single_adapt", "use_vq": True, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": z24, "hyper": []}, LitZhang2024LyapPPOPolicy(z24)),
            ({"arm": "Becker2025_HybridCG_DynResidual", "seed": 11, "kind": "becker2025_hybrid_cg", "use_vq": False, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": [], "hyper": Becker2025HybridCGDynPolicy(beck).as_hyper_list()}, Becker2025HybridCGDynPolicy(beck)),
            ({"arm": "GateEDF_DynHeuristic", "seed": 11, "kind": "gate_edf_dyn_heur", "use_vq": False, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": [], "hyper": LitJointFlow2025GateEDFPolicy(jf).as_hyper_list()}, LitJointFlow2025GateEDFPolicy(jf)),
            ({"arm": "CG_Type1_PF", "seed": 11, "kind": "cg_type1_pf", "use_vq": False, "use_oarc_la": False, "r_min": -1, "r_stress": -1, "theta": [], "hyper": []}, CGType1PFBaseline(name="CG_Type1_PF")),
        ]
        with tempfile.TemporaryDirectory() as td:
            rep = verify_cross_language_grant_parity_v73_1(arms, Path(td), n_snapshots=32)
            self.assertEqual(rep["total_mismatches"], 0)
            self.assertTrue(rep["exact_100pct_parity_all_arms"])


if __name__ == "__main__":
    unittest.main()
