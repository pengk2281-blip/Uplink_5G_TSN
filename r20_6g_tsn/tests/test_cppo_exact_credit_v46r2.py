"""Unit Tests for Round-2 `P1-1` Exact Delayed Credit Attribution (`cppo_exact_credit_v46r2.py`)."""
from __future__ import annotations

import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import ExactCreditCMDPCollector
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import AUDIT_OUT_DIR, verify_all_71_prior_locks_untouched


class TestCPPOExactCreditR2(unittest.TestCase):
    def test_all_74_existing_locks_untouched(self) -> None:
        v4_n, v45_n = verify_all_71_prior_locks_untouched()
        aud_n = _check_protocol_hashes(AUDIT_OUT_DIR / "PROTOCOL.md")
        self.assertEqual(v4_n + v45_n + aud_n, 74)

    def test_exact_async_grant_and_prot_miss_back_attribution(self) -> None:
        dim_a = num_hlg_policy_params()
        theta = [0.08 * keyed_normal("v46r2_u", 1, "a", d) for d in range(dim_a)]
        theta[224] = 1.55
        cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
        coll = ExactCreditCMDPCollector(theta, 0.30, "v46r2_u", 1, use_vq=True)
        res = run_episode("dev", 1000, cfg, coll, SeedSplitConfig(), False, sinr_offset_db=-2.0)

        self.assertGreater(len(coll.transitions), 100)
        # Must attribute real NW-TT timely async completions directly back to grant transitions!
        self.assertGreater(coll._n_exact_async_attrs, 5)
        self.assertEqual(res.class_timely["async_event"], sum(coll._async_timely_cnt))
        # Ensure positive rewards actually landed inside earlier decision batches (not only the final batch!)
        early_pos = sum(1 for tr in coll.transitions[:-5] if tr.step_reward > 0.5)
        self.assertGreater(early_pos, 5)
        # Ensure skip history attributed periodic misses under -2 dB harsh clutter (if any missed)
        if not res.all_protected_slas_met or sum(coll._last_miss) > 0:
            early_cost = sum(1 for tr in coll.transitions[:-5] if tr.step_cost > 0.1)
            self.assertGreater(early_cost, 0)


if __name__ == "__main__":
    unittest.main()
