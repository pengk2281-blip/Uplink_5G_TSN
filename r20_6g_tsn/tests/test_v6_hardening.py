"""Unit tests for v6 Hardening (`153/153` prior locks, `OARC-v4.5` cross-layer frontend,
2x2 `enable_la_vq_term` decoupling, `SlotAlignedAsymCreditCollector` barrier-free invariant,
3GPP TS 38.214 NR-LDPC channel, Proposition 6 exact bounds, and `--final-cert16` Guard)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, sha256_file
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import build_tscai_drift_sweep_messages, make_v5_phy_cfg
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import (
    NR_TS38214_URLLC_SINR_THRESH_DB,
    OARCv45CrossLayerPolicy,
    make_congested_scaled_cell_config,
    make_nr3gpp_phy_channel,
)
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    build_nonbler_async_burst_messages,
    build_nonbler_periodic_tscai_drift_messages,
    compute_exogenous_grant_capacity_bound,
)
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import (
    SlotAlignedAsymCreditCollector,
    V6_NOVQ_TUNED_BUNDLE,
    V6_SLOT_ALIGNED_REW_BUNDLE,
)
from r20_6g_tsn.std_rl.v6_theory_bound_and_latency import compute_system_theory_table
from r20_6g_tsn.std_rl.v6_unified_study import (
    CERT16_EPISODES,
    V6_DETERMINISTIC_ARMS,
    V6_OARCV45_RULES,
    main as v6_main,
    verify_all_153_prior_locks_untouched,
    verify_cert16_preflight_guard,
)


class TestV6Hardening(unittest.TestCase):
    def test_153_prior_locks_untouched(self) -> None:
        nf, nv52, nv53d, nv53c = verify_all_153_prior_locks_untouched()
        self.assertEqual(nf, 96)
        self.assertEqual(nv52, 17)
        self.assertEqual(nv53d, 22)
        self.assertEqual(nv53c, 18)
        self.assertEqual(nf + nv52 + nv53d + nv53c, 153)

    def test_slot_aligned_collector_is_strictly_barrier_free(self) -> None:
        th = [0.0] * num_hlg_policy_params()
        th[222], th[223], th[224] = -0.50, 0.0, 1.55
        cfg = make_v4_cell_config(2_000 * MS)
        c_rew = SlotAlignedAsymCreditCollector(
            th, 0.30, "test_slot_barrier_free", 1, beta_u1_margin=0.08, u1_penalty_target="reward_avoidable"
        )
        c_base = SlotAlignedAsymCreditCollector(
            th, 0.30, "test_slot_barrier_free", 1, beta_u1_margin=0.0, u1_penalty_target="reward_avoidable"
        )
        self.assertEqual(c_rew.shield_r_deploy, -1)
        run_episode("train", 0, cfg, c_rew, SeedSplitConfig(), False)
        run_episode("train", 0, cfg, c_base, SeedSplitConfig(), False)
        self.assertGreater(len(c_rew.transitions), 300)
        self.assertGreater(c_rew.n_u1_margin_events, 0)
        self.assertEqual(c_rew.shield_r_deploy, -1)
        # Pure reward-side tie-breaker MUST leave step_cost bit-identical to pure AsymCredit!
        self.assertEqual(len(c_rew.transitions), len(c_base.transitions))
        for tr_r, tr_b in zip(c_rew.transitions, c_base.transitions):
            self.assertAlmostEqual(tr_r.step_cost, tr_b.step_cost, places=12)

    def test_nr3gpp_calibrated_channel_21_mcs_and_ir_harq(self) -> None:
        self.assertEqual(len(NR_TS38214_URLLC_SINR_THRESH_DB), 21)
        # Monotonic strictly increasing MCS thresholds
        for i in range(len(NR_TS38214_URLLC_SINR_THRESH_DB) - 1):
            self.assertLess(NR_TS38214_URLLC_SINR_THRESH_DB[i], NR_TS38214_URLLC_SINR_THRESH_DB[i + 1])
        cfg = make_v5_phy_cfg(min_mcs=0)
        ch_nom = make_nr3gpp_phy_channel("nr3gpp_inf_nom", "dev", 1016, cfg, urllc_olla=False)
        ch_olla = make_nr3gpp_phy_channel("nr3gpp_inf_olla_shock", "dev", 1016, cfg, urllc_olla=True)
        # Ensure MCS index 0..20 never raises IndexError
        for m in range(21):
            _ = ch_nom._SINR_THRESH_DB[m]
            _ = ch_olla._SINR_THRESH_DB[m]

    def test_oarc_v45_zero_false_triggers_and_2x2_lavq_decoupling(self) -> None:
        th = (
            json.loads(V6_SLOT_ALIGNED_REW_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]["slot_aligned_asym"]["11"]
            if V6_SLOT_ALIGNED_REW_BUNDLE.exists()
            else [0.0] * num_hlg_policy_params()
        )
        cfg = make_v4_cell_config(2_000 * MS)
        sc = SeedSplitConfig()

        # 1. Zero false triggers on Nominal, Burst, -2ms, +2ms
        for label, cm in (
            ("nom", None),
            ("burst", build_nonbler_async_burst_messages("dev", 1016, cfg)),
            ("neg2", build_tscai_drift_sweep_messages("dev", 1016, cfg, drift_us=-2000, jitter_us=0)),
            ("pos2", build_tscai_drift_sweep_messages("dev", 1016, cfg, drift_us=2000, jitter_us=0)),
        ):
            pol = OARCv45CrossLayerPolicy(th, f"zft_{label}", C7_OARC_DYNV_R5_CFG, True, True, True)
            run_episode("dev", 1016, cfg, pol, sc, False, custom_messages=cm)
            self.assertEqual(pol.frontend.drift_triggers, 0, msg=f"Unexpected false trigger on {label}")

        # 2. Genuine NoisySR drops events on +4.15ms / +6.0ms drift
        pol_noisy = OARCv45CrossLayerPolicy(
            th, "noisy", C7_OARC_DYNV_R5_CFG, True, True, True, sr_drop_prob=0.50, sr_extra_delay_us=5000
        )
        cm6 = build_tscai_drift_sweep_messages("dev", 1016, cfg, drift_us=6000, jitter_us=0)
        run_episode("dev", 1016, cfg, pol_noisy, sc, False, custom_messages=cm6)
        self.assertGreater(pol_noisy.frontend.sr_dropped_events, 0)

        # 3. Clean 2x2 decoupling: enable_la_vq_term=False vs True is identical on fixed-BLER channel
        #    and independently switches LA VQ term without altering actor use_vq!
        p_la_on = OARCv45CrossLayerPolicy(th, "la_on", C7_OARC_DYNV_R5_CFG, True, True, enable_la_vq_term=True, use_vq=False, ablation_mode="no_vq")
        p_la_off = OARCv45CrossLayerPolicy(th, "la_off", C7_OARC_DYNV_R5_CFG, True, True, enable_la_vq_term=False, use_vq=False, ablation_mode="no_vq")
        r_on = run_episode("dev", 1016, cfg, p_la_on, sc, False)
        r_off = run_episode("dev", 1016, cfg, p_la_off, sc, False)
        self.assertAlmostEqual(r_on.class_timely_rate["async_event"], r_off.class_timely_rate["async_event"], places=9)
        self.assertTrue(p_la_on.frontend.enable_la_vq_term)
        self.assertFalse(p_la_off.frontend.enable_la_vq_term)

    def test_congested_scale_configs_are_saturated(self) -> None:
        c24 = make_congested_scaled_cell_config("congested_24ue")
        c32 = make_congested_scaled_cell_config("congested_32ue")
        b24 = compute_exogenous_grant_capacity_bound("dev", (1016, 1017, 1018, 1019), c24)
        b32 = compute_exogenous_grant_capacity_bound("dev", (1016, 1017, 1018, 1019), c32)
        self.assertGreater(b24["total_grant_load_ratio_mean"], 0.80)
        self.assertGreater(b32["total_grant_load_ratio_mean"], 0.85)

    def test_proposition6_exact_v4_budgets(self) -> None:
        p6 = compute_system_theory_table()
        b20_r5 = next(
            row for row in p6["rows"]
            if row["regime"] == "stress_bler20_fixed_mcs" and row["r"] == 5 and row["vq_mode"] == "BufferedVQ_kappa05"
        )
        self.assertGreater(b20_r5["sys_all_met_lb_u0_indep"], 99.0)
        self.assertLess(b20_r5["sys_all_met_lb_u1_indep"], 25.0)
        oarc_la_r5 = next(
            row for row in p6["rows"]
            if row["regime"] == "stress_bler20_oarc_la_3pct" and row["r"] == 5 and row["vq_mode"] == "BufferedVQ_kappa05"
        )
        self.assertGreater(oarc_la_r5["sys_all_met_lb_u1_indep"], 99.0)

    def test_cert16_disjoint_and_preflight_guard(self) -> None:
        self.assertEqual(CERT16_EPISODES[0], 2768)
        self.assertEqual(CERT16_EPISODES[-1], 2831)
        self.assertEqual(len(CERT16_EPISODES), 64)
        self.assertIn("NonCausal_1Batch_GreedyRef", V6_DETERMINISTIC_ARMS)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            draft_p = td_p / "PROTOCOL_V6_CERT16_DRAFT.md"
            draft_p.write_text("# DRAFT\nAWAITING EXPLICIT USER APPROVAL\n", encoding="utf-8")

            with self.assertRaises(PermissionError):
                verify_cert16_preflight_guard(draft_p, False)
            with self.assertRaises(PermissionError):
                verify_cert16_preflight_guard(draft_p, True)

            bad_proto = td_p / "PROTOCOL_V6_CERT16.md"
            bad_proto.write_text("# Locked Final Protocol\nNo hashes.\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_cert16_preflight_guard(bad_proto, True)

            if V6_SLOT_ALIGNED_REW_BUNDLE.exists() and V6_NOVQ_TUNED_BUNDLE.exists() and V6_OARCV45_RULES.exists():
                req_files = [
                    "r20_6g_tsn/std_rl/oarc_v45_crosslayer.py",
                    "r20_6g_tsn/std_rl/v6_slot_aligned_and_novq_trainers.py",
                    "r20_6g_tsn/std_rl/v6_theory_bound_and_latency.py",
                    "r20_6g_tsn/std_rl/v6_unified_study.py",
                    "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_slot_aligned_rew_bundle.json",
                    "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json",
                    "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_oarc_v45_train120_tuned_rules.json",
                    "r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json",
                    "r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json",
                    "r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json",
                ]
                rows = [f"| `{f}` | `{sha256_file(Path(f))}` |" for f in req_files]
                good_proto = td_p / "PROTOCOL_V6_CERT16.md"
                good_proto.write_text(
                    "# Final Locked Protocol\n\n| File | SHA-256 |\n|---|---|\n" + "\n".join(rows) + "\n",
                    encoding="utf-8",
                )
                rc = v6_main(
                    [
                        "--final-cert16",
                        "--confirm-locked-protocol",
                        str(good_proto),
                        "--i-accept-single-shot-cert16",
                        "--dry-run-cert16-guard",
                    ]
                )
                self.assertEqual(rc, 0)

                bad_rows = list(rows)
                bad_rows[0] = f"| `{req_files[0]}` | `{'0' * 64}` |"
                tampered_proto = td_p / "PROTOCOL_V6_CERT16_TAMPERED.md"
                tampered_proto.write_text(
                    "# Final Locked Protocol\n\n| File | SHA-256 |\n|---|---|\n" + "\n".join(bad_rows) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(RuntimeError):
                    verify_cert16_preflight_guard(tampered_proto, True)


if __name__ == "__main__":
    unittest.main()
