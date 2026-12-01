"""Unit tests for v5.3 Hardening (`Asym_NoVQ_SamePID`, `NonCausal_1Batch_GreedyRef`, `10x64` CF, and `--final-cert15` Guard)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, sha256_file
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v5_3_train_asym_novq import AsymNoVQExactCollector, V53_ASYM_NOVQ_BUNDLE
from r20_6g_tsn.std_rl.v5_3_unified_study import (
    DETERMINISTIC_ARMS,
    main as v53_main,
    verify_all_113_prior_locks_untouched,
    verify_cert15_preflight_guard,
)


class TestV53Hardening(unittest.TestCase):
    def test_113_prior_locks_untouched(self) -> None:
        n_frozen, n_v52 = verify_all_113_prior_locks_untouched()
        self.assertEqual(n_frozen, 96)
        self.assertEqual(n_v52, 17)

    def test_asym_novq_collector_zero_vq_leakage(self) -> None:
        th = [0.0] * num_hlg_policy_params()
        th[224] = 2.0  # non-zero w_vq logit must be completely ignored when use_vq=False
        cfg = make_v4_cell_config(2_000 * MS)
        c = AsymNoVQExactCollector(th, 0.30, "test_novq_zero_leak", 1, cost_lookback_k=3, miss_cost_weight=1.40)
        run_episode("train", 0, cfg, c, SeedSplitConfig(), False)
        self.assertEqual(c.w_vq, 0.0)
        self.assertEqual(c.safety_kappa, 0.0)
        self.assertEqual(c.pos_drift_weight, 0.0)
        self.assertEqual(c.q_level_weight, 0.0)
        self.assertEqual(max(abs(x) for x in c._buf_q), 0.0)
        self.assertGreater(len(c.transitions), 300)
        self.assertEqual(max(abs(f[15]) for tr in c.transitions for f in tr.elig_feats), 0.0)
        self.assertEqual(
            max(max(abs(tr.critic_feat[5]), abs(tr.critic_feat[6]), abs(tr.critic_feat[7])) for tr in c.transitions),
            0.0,
        )
        self.assertLessEqual(c.max_async_attr_lag, 1)
        self.assertLessEqual(c.max_cost_attr_lag, 2)
        # Verify exact matched PID config values
        self.assertEqual(V46_EC_CPPO_VQ_CFG.lam_max, 2.2)
        self.assertEqual(V46_EC_CPPO_VQ_CFG.lam_init, 0.65)

    def test_honest_noncausal_reference_naming(self) -> None:
        self.assertIn("NonCausal_1Batch_GreedyRef", DETERMINISTIC_ARMS)
        self.assertNotIn("NonCausal_Oracle_ProtSLA", DETERMINISTIC_ARMS)

    def test_cert15_preflight_guard_refusals_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            draft_p = td_p / "PROTOCOL_V5_3_CERT15_DRAFT.md"
            draft_p.write_text("# DRAFT\nAWAITING EXPLICIT USER APPROVAL\n", encoding="utf-8")

            # 1. Refuses without --i-accept-single-shot-cert15
            with self.assertRaises(PermissionError):
                verify_cert15_preflight_guard(draft_p, False)

            # 2. Refuses DRAFT filename / content
            with self.assertRaises(PermissionError):
                verify_cert15_preflight_guard(draft_p, True)

            # 3. Refuses missing required SHA-256 table
            bad_proto = td_p / "PROTOCOL_V5_3_CERT15.md"
            bad_proto.write_text("# Locked Final Protocol\nNo hashes here.\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_cert15_preflight_guard(bad_proto, True)

            # 4. If bundle already exists, test full valid dry-run AND hash-mismatch refusal!
            if V53_ASYM_NOVQ_BUNDLE.exists():
                req_files = [
                    "r20_6g_tsn/std_rl/oarc_v4_crosslayer.py",
                    "r20_6g_tsn/std_rl/v5_1_unified_dev64_study.py",
                    "r20_6g_tsn/std_rl/v5_3_train_asym_novq.py",
                    "r20_6g_tsn/std_rl/v5_3_unified_study.py",
                    "r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json",
                    "r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json",
                    "r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128/v46_ec_cppo_trained_bundle.json",
                    "r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json",
                    "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c8_final_freeze_20261127/c8_train120_tuned_rules.json",
                    "r20_6g_tsn/artifacts/v5_1_unified_dev64_20261130/v52_oarc_v4_train120_tuned_rules.json",
                ]
                rows = [f"| `{f}` | `{sha256_file(Path(f))}` |" for f in req_files]
                good_proto = td_p / "PROTOCOL_V5_3_CERT15.md"
                good_proto.write_text(
                    "# Final Locked Protocol\n\n| File | SHA-256 |\n|---|---|\n" + "\n".join(rows) + "\n",
                    encoding="utf-8",
                )
                rc = v53_main(
                    [
                        "--final-cert15",
                        "--confirm-locked-protocol",
                        str(good_proto),
                        "--i-accept-single-shot-cert15",
                        "--dry-run-cert15-guard",
                    ]
                )
                self.assertEqual(rc, 0)

                # Tamper one hash -> MUST refuse!
                bad_rows = list(rows)
                bad_rows[0] = f"| `{req_files[0]}` | `{'0' * 64}` |"
                tampered_proto = td_p / "PROTOCOL_V5_3_CERT15_TAMPERED.md"
                tampered_proto.write_text(
                    "# Final Locked Protocol\n\n| File | SHA-256 |\n|---|---|\n" + "\n".join(bad_rows) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(RuntimeError):
                    verify_cert15_preflight_guard(tampered_proto, True)


if __name__ == "__main__":
    unittest.main()
