"""Unit Tests for Official `v4.6-ExactCredit-CPPO` Successor Package."""
from __future__ import annotations

import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import ExactCreditCMDPCollector
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import (
    CERT13_EPISODES,
    V46_EC_CPPO_NOVQ_CFG,
    V46_EC_CPPO_VQ_CFG,
    verify_all_74_prior_locks_untouched,
)


class TestV46ExactCreditPackage(unittest.TestCase):
    def test_all_74_prior_locks_untouched_and_disjoint_cert13(self) -> None:
        v4_n, v45_n, aud_n = verify_all_74_prior_locks_untouched()
        self.assertEqual(v4_n + v45_n + aud_n, 74)
        # Strictly disjoint from CERT1..CERT12 [2000..2575]
        self.assertEqual(CERT13_EPISODES[0], 2576)
        self.assertEqual(CERT13_EPISODES[-1], 2639)
        self.assertEqual(len(CERT13_EPISODES), 64)

    def test_equal_960ep_budget_and_novq_feature_zeroing(self) -> None:
        self.assertEqual(V46_EC_CPPO_VQ_CFG.iterations * V46_EC_CPPO_VQ_CFG.episodes_per_iter + V46_EC_CPPO_VQ_CFG.n_val_evals * 12, 960)
        self.assertEqual(V46_EC_CPPO_NOVQ_CFG.iterations * V46_EC_CPPO_NOVQ_CFG.episodes_per_iter + V46_EC_CPPO_NOVQ_CFG.n_val_evals * 12, 960)
        self.assertGreaterEqual(V46_EC_CPPO_NOVQ_CFG.lam_max, 15.0)

        theta = [0.05 * keyed_normal("v46_nv", 1, "a", d) for d in range(num_hlg_policy_params())]
        cfg = make_v4_cell_config(episode_duration_ns=800 * MS)
        coll = ExactCreditCMDPCollector(theta, 0.30, "v46_nv", 1, use_vq=False)
        run_episode("dev", 1000, cfg, coll, SeedSplitConfig(), False)
        self.assertEqual(coll.w_vq, 0.0)
        self.assertTrue(all(f[15] == 0.0 for tr in coll.transitions for f in tr.elig_feats))


if __name__ == "__main__":
    unittest.main()
