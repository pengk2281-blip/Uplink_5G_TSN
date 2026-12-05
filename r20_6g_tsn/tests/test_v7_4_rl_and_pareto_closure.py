"""Unit tests for `v7.4` Unified RL Effectiveness, Non-Divergent `5s` QMIX, & Explicit Pareto Closure."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_LOO_NOCBF_CFG
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import run_episode_zero_fallback_credit
from r20_6g_tsn.std_rl.v7_2_trainers import V72_ZEROFB_VQ_BUNDLE
from r20_6g_tsn.std_rl.v7_3_surgical_core import (
    LGQP_AGENT_PARAM_DIM,
    LGQP_MIXER_PARAM_DIM,
    OARCv73Native225Policy,
)
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import (
    FixedPLCPriorityPureVQDPPPolicy,
    HARQSlackExactMsgCollector,
    Stabilized5sQMixCollector,
    compile_v74_cpp_stack,
    compute_stabilized_5s_qlambda_samples,
    exact_two_sided_sign_p,
    fmt_exact_sign_p,
    run_standalone_cpp17_stack_v74,
    verify_all_291_prior_locks_untouched,
    verify_cross_language_grant_parity_v74,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import LinearIndexOARCv5Policy
from r20_6g_tsn.std_rl.v7_trainers import V7_OARCV5_RULES


class TestV74RLAndParetoClosure(unittest.TestCase):
    def test_01_all_291_prior_locks_untouched(self) -> None:
        locks = verify_all_291_prior_locks_untouched()
        self.assertEqual(locks["total"], 291)
        self.assertEqual(locks["v7_3_1"], 12)

    def test_02_harq_slack_collector_zero_fallback_and_selective_u1_gate(self) -> None:
        zfb = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))
        th = zfb["checkpoints"]["slot_aligned_v72_zfb_vq"]["11"]
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        sc = SeedSplitConfig()
        coll = HARQSlackExactMsgCollector(
            th, 0.25, "test_v74_hs", 1, shield_r_deploy=-1, beta_u1_margin=0.25, use_vq=True, assert_zero_fallback=True
        )
        res = run_episode_zero_fallback_credit("train", 0, cfg, coll, sc, False)
        self.assertEqual(coll.n_fallback_ptr_used, 0)
        self.assertEqual(coll.n_missing_map_error, 0)
        self.assertGreater(len(coll.transitions), 300)
        self.assertGreaterEqual(res.class_timely_rate["async_event"], 0.50)

    def test_03_stabilized_5s_qmix_collector_and_qlambda_targets(self) -> None:
        cfg_2s = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        sc = SeedSplitConfig()
        th_ag = [0.01] * LGQP_AGENT_PARAM_DIM
        psi_mx = [0.01] * LGQP_MIXER_PARAM_DIM
        coll = Stabilized5sQMixCollector(th_ag, 0.10, 2.50, "test_v74_qm", 1)
        run_episode("train", 0, cfg_2s, coll, sc, False)
        smps = compute_stabilized_5s_qlambda_samples(coll.raw_steps, th_ag, th_ag, psi_mx)
        self.assertEqual(len(smps), len(coll.raw_steps))
        self.assertTrue(all(-15.0 <= s.q_lambda_target <= 15.0 for s in smps))

    def test_04_cpp17_v74_parity_and_dual_bler_accounting(self) -> None:
        compile_v74_cpp_stack()
        zfb = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_v72_zfb_vq"]["11"]
        p1 = json.loads(Path("r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json").read_text(encoding="utf-8"))["checkpoints"]["linear_idx_cem"]["11"]
        vr = json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8"))["best_vqdpp"]["params"]
        hy = [vr["v_async"], vr["base_plc"], vr["base_vis"], vr["w_plc"], vr["w_vis"], vr["w_fair"], vr["prb_pen"]]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            arms = [
                ({"arm": "rl_raw", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": zfb, "hyper": []}, OARCv73Native225Policy(zfb, "rl_raw", C6_LOO_NOCBF_CFG, r_stress=-1)),
                ({"arm": "lin_raw", "seed": 11, "kind": "linear_idx_oarc_v5", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": p1, "hyper": []}, LinearIndexOARCv5Policy(p1, "lin_raw", C6_LOO_NOCBF_CFG, r_stress=-1)),
                ({"arm": "fp_pure", "seed": 11, "kind": "fixed_plc_pure_vqdpp", "use_vq": True, "r_min": 3, "r_stress": 5, "theta": [], "hyper": hy}, FixedPLCPriorityPureVQDPPPolicy(vr, "fp_pure", OARC_V61_ADAPT_BASE_CFG, r_stress=5)),
            ]
            par = verify_cross_language_grant_parity_v74(arms, td_p, n_snapshots=16)
            self.assertEqual(par["total_mismatches"], 0)

            out_j = td_p / "eesm_bler.json"
            doc = run_standalone_cpp17_stack_v74(
                [{"arm": "rl_bs", "seed": 11, "kind": "oarc_v5_mlp", "use_vq": True, "r_min": 3, "r_stress": 5, "theta": zfb, "hyper": []}],
                out_j, ep_start=0, ep_count=2, regime="cpp_16ue_bler20_eesm3db",
            )
            agg = doc["results"][0]["agg"]
            self.assertGreater(agg["pre_la_init_bler"], agg["emp_init_bler"])

    def test_05_scientific_sign_p_formatter(self) -> None:
        p64 = exact_two_sided_sign_p(64, 0)
        self.assertGreater(p64, 0.0)
        s64 = fmt_exact_sign_p(p64)
        self.assertIn("e-", s64)
        self.assertNotEqual(s64, "0.0")


if __name__ == "__main__":
    unittest.main()
