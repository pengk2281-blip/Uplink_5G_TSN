"""Unit tests for v4.6 Hardening Pack: Bit-Exact Real-Time Kernel, C99 Ref, Propositions 1-5 & 6 Core SVGs."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import OLLAInspiredChannel, make_pure_sla_tighten_cfg
from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R5_CFG,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R4_CFG, C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.std_rl.fast_oarc_kernel import FastOARCv3Scheduler, measure_isolated_latency_us
from r20_6g_tsn.std_rl.generate_v46_core_figures import CORE_FIG_DIR
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_OUT_DIR, V46_TRAINED_BUNDLE
from r20_6g_tsn.std_rl.theory_verification_v46 import (
    V46_THEORY_JSON,
    verify_prop1_v46_dominance,
    verify_prop2_freedman_and_ewma,
    verify_prop3_emri_telescoping,
    verify_prop4_lex_bbf_non_preemption,
    verify_prop5_causal_credit_attribution,
)


class TestV46HardeningKernelAndTheory(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.b46 = json.loads(V46_TRAINED_BUNDLE.read_text(encoding="utf-8"))
        cls.th = cls.b46["checkpoints"]["ec_cppo_vq"]["11"]
        cls.th_nv = cls.b46["checkpoints"]["ec_cppo_novq"]["11"]

    def test_bit_exact_sha256_parity_across_scales_knobs_and_shocks(self) -> None:
        sc = SeedSplitConfig()
        c16 = make_v4_cell_config()
        c20 = make_scaled_cell_config("load_20ue")
        c24 = make_scaled_cell_config("bw30_24ue")
        c32 = make_scaled_cell_config("bw40_32ue")
        cases = [
            ("16_r5", c16, self.th, True, "full", C7_OARC_DYNV_R5_CFG, False, None),
            ("16_r3", c16, self.th, True, "full", C5_OARC_DYNV_R3_CFG, False, None),
            ("16_r4", c16, self.th, True, "full", C7_OARC_DYNV_R4_CFG, False, None),
            ("16_r2", c16, self.th, True, "full", C5_OARC_DYNV_R2_CFG, False, None),
            ("16_st5", c16, self.th, True, "full", C5_STATIC_R5_CFG, False, None),
            ("16_nv5", c16, self.th_nv, False, "no_vq", C7_OARC_DYNV_R5_CFG, True, None),
            ("16_tight", make_pure_sla_tighten_cfg(c16), self.th, True, "full", C7_OARC_DYNV_R5_CFG, False, None),
            (
                "16_olla",
                c16,
                self.th,
                True,
                "full",
                C7_OARC_DYNV_R5_CFG,
                False,
                lambda: OLLAInspiredChannel("dev", 1002, 16, c16.total_batches, c16.channel),
            ),
            ("20_r5", c20, self.th, True, "full", C7_OARC_DYNV_R5_CFG, False, None),
            ("24_r5", c24, self.th, True, "full", C7_OARC_DYNV_R5_CFG, False, None),
            ("32_r5", c32, self.th, True, "full", C7_OARC_DYNV_R5_CFG, False, None),
            ("32_r3", c32, self.th, True, "full", C5_OARC_DYNV_R3_CFG, False, None),
        ]
        for nm, cfg, w, uv, am, ocfg, al, ch_fn in cases:
            r_ref = run_episode("dev", 1002, cfg, OARCv3CleanPolicy(w, uv, "ref", am, ocfg, al), sc, False, custom_channel=(ch_fn() if ch_fn else None))
            r_fast = run_episode("dev", 1002, cfg, FastOARCv3Scheduler(w, uv, "fast", am, ocfg, al), sc, False, custom_channel=(ch_fn() if ch_fn else None))
            self.assertEqual(r_ref.decision_trace_sha256, r_fast.decision_trace_sha256, f"SHA mismatch on {nm}")
            self.assertEqual(r_ref.timely_messages_gated, r_fast.timely_messages_gated, f"Timely mismatch on {nm}")

    def test_isolated_realtime_sub500us_both_16ue_and_32ue(self) -> None:
        bench_path = V46_OUT_DIR / "isolated_realtime_latency_benchmark.json"
        self.assertTrue(bench_path.exists())
        data = json.loads(bench_path.read_text(encoding="utf-8"))["rows"]
        for lbl in (
            "EC_CPPO_DynV_r5 (Fast Bit-Exact Kernel)",
            "EC_CPPO_DynV_r3 (Fast Bit-Exact Kernel)",
        ):
            self.assertLess(data[lbl]["lat_16ue"]["p99_us"], 500.0, f"16-UE P99 >= 500 us for {lbl}")
            self.assertLess(data[lbl]["lat_32ue"]["p99_us"], 500.0, f"32-UE P99 >= 500 us for {lbl}")
        # Also live-spot-check 32-UE r=5 < 500 us
        c32 = make_scaled_cell_config("bw40_32ue")
        live = measure_isolated_latency_us(c32, FastOARCv3Scheduler(self.th, True, "live32", "full", C7_OARC_DYNV_R5_CFG), n_batches=120, warmup_batches=20, n_trials=3, cooldown_s=0.1)
        self.assertLess(live["p99_us"], 500.0)

    def test_c99_reference_kernel_hygiene(self) -> None:
        h_path = Path("r20_6g_tsn/std_rl/c_kernel/oarc_ec_scheduler_ref.h")
        c_path = Path("r20_6g_tsn/std_rl/c_kernel/oarc_ec_scheduler_ref.c")
        self.assertTrue(h_path.exists() and c_path.exists())
        h_txt = h_path.read_text(encoding="utf-8")
        c_txt = c_path.read_text(encoding="utf-8")
        self.assertIn("#define OARC_NUM_PARAMS     225", h_txt)
        self.assertIn("#define OARC_INPUT_DIM      18", h_txt)
        self.assertIn("#define OARC_HIDDEN_DIM     10", h_txt)
        self.assertNotIn("malloc(", c_txt)
        self.assertNotIn("calloc(", c_txt)
        self.assertIn("oarc_select_grants_c99", c_txt)

    def test_propositions_1_to_5_programmatic_verification(self) -> None:
        p1 = verify_prop1_v46_dominance()
        p2 = verify_prop2_freedman_and_ewma()
        p3 = verify_prop3_emri_telescoping()
        p4 = verify_prop4_lex_bbf_non_preemption()
        p5 = verify_prop5_causal_credit_attribution()
        self.assertTrue(p1["single_miss_dominates_under_stress"])
        self.assertLess(p1["q_dom_u0_stress_any_max"], 0.60)
        self.assertTrue(p2["passed"])
        self.assertTrue(p3["passed"])
        self.assertTrue(p4["passed"])
        self.assertEqual(p4["live_non_preemption_audit"]["r5_default"]["non_preemption_violations"], 0)
        self.assertEqual(p4["live_non_preemption_audit"]["r3_efficiency"]["non_preemption_violations"], 0)
        self.assertTrue(p5["passed"])
        self.assertEqual(p5["cpg_cross_batch_misattribution_rate"], 0.0)
        self.assertTrue(V46_THEORY_JSON.exists())
        saved = json.loads(V46_THEORY_JSON.read_text(encoding="utf-8"))
        self.assertTrue(saved["ALL_PROPOSITIONS_VERIFIED"])

    def test_6_core_submission_figures_zero_overflow_zero_overlap(self) -> None:
        expected = [
            "core_fig0_system_architecture_and_timing.svg",
            "core_fig1_3gen_pareto_frontier.svg",
            "core_fig2_unified_loo_and_prop1.svg",
            "core_fig3_causal_credit_and_autonomy.svg",
            "core_fig4_extval_and_cross_scale.svg",
            "core_fig5_sensitivity_and_slip_profile.svg",
            "core_fig6_realtime_latency_16_32ue.svg",
        ]
        for fn in expected:
            p = CORE_FIG_DIR / fn
            self.assertTrue(p.exists(), f"Missing core figure {p}")
            assert_svg_clean_layout(p)


if __name__ == "__main__":
    unittest.main()
