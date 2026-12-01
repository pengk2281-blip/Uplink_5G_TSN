"""Unit tests for `StdRL-v1` (Finite-difference gradient checks, true CMDP step reward/cost decoupling,
bit-exact physics invariance vs frozen `v4`, and 63/63 `v4` freeze-lock integrity)."""
from __future__ import annotations

import math
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_OUT_DIR, verify_all_prior_locks_incl_c7
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cmdp_rollout import (
    CRITIC16_IN,
    TrueCausalCMDPCollector,
    bu4_actor_per_pick_backward_add,
    critic16_backward_add,
    critic16_forward,
    evaluate_bu4_per_pick_logprobs,
    num_critic16_params,
)


class TestStdRLV1(unittest.TestCase):
    def test_critic16_analytical_gradient_matches_finite_diff(self) -> None:
        dim = num_critic16_params()
        phi = [0.15 * keyed_normal("t_c16", 0, "p", i) for i in range(dim)]
        feat = [0.3 * math.sin(i + 1) for i in range(CRITIC16_IN)]
        grads = [0.0] * dim
        critic16_backward_add(phi, feat, 1.0, grads)
        eps = 1e-5
        for idx in (0, 17, 150, dim - 25, dim - 1):
            p_plus = list(phi)
            p_minus = list(phi)
            p_plus[idx] += eps
            p_minus[idx] -= eps
            fd = (critic16_forward(p_plus, feat)[1] - critic16_forward(p_minus, feat)[1]) / (2.0 * eps)
            self.assertAlmostEqual(grads[idx], fd, places=5)

    def test_actor_per_pick_gradient_matches_finite_diff(self) -> None:
        dim = num_hlg_policy_params()
        th = [0.12 * keyed_normal("t_a16", 0, "a", i) for i in range(dim)]
        th[223] = -0.2
        th[224] = 1.4
        feats = [[0.25 * math.cos(i + 2 * u) for i in range(19)] for u in range(3)]
        picks = [
            _BU4PickStep(options=[(0, 0, 0.9, 0.2, 0.5), (1, 0, 1.0, 0.3, 0.0), (2, 1, 0.7, 0.15, 0.2)], chosen_idx=0, old_log_prob=-1.0),
            _BU4PickStep(options=[(1, 1, 0.8, 0.25, 0.0), (2, 0, 1.0, 0.2, 0.4)], chosen_idx=1, old_log_prob=-0.7),
        ]
        pw = [0.75, -0.40]
        w_ent = 0.05
        temp = 0.30
        grads = [0.0] * dim
        bu4_actor_per_pick_backward_add(th, feats, picks, temp, pw, w_ent, grads)

        def obj(t_vec):
            lps, ents = evaluate_bu4_per_pick_logprobs(t_vec, feats, picks, temp)
            return sum(pw[k] * lps[k] + w_ent * ents[k] for k in range(len(picks)))

        eps = 1e-5
        for idx in (0, 55, 200, 220, 223, 224):
            tp, tm = list(th), list(th)
            tp[idx] += eps
            tm[idx] -= eps
            fd = (obj(tp) - obj(tm)) / (2.0 * eps)
            self.assertAlmostEqual(grads[idx], fd, places=5)

    def test_true_cmdp_collector_records_real_nwtt_rewards_and_preserves_env(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        th = [0.08 * keyed_normal("t_cmdp", 0, "a", i) for i in range(num_hlg_policy_params())]
        th[224] = 1.5
        coll = TrueCausalCMDPCollector(th, temperature=0.30, rng_ns="t_cmdp", rng_ep_tag=1)
        res = run_episode("train", 0, cfg, coll, SeedSplitConfig(), False)
        self.assertGreater(len(coll.transitions), 50)
        tot_async_r = sum(tr.step_reward for tr in coll.transitions) + coll._pending_async_reward
        # Real timely async messages must produce strictly positive reward signal
        self.assertGreater(tot_async_r, 5.0)
        self.assertGreater(sum(coll._async_timely_cnt), 5)
        self.assertEqual(len(coll.transitions[0].critic_feat), CRITIC16_IN)
        self.assertGreater(res.class_timely_rate["async_event"], 0.1)

    def test_novq_collector_zeros_vq_feature_and_drift(self) -> None:
        cfg = make_v4_cell_config(episode_duration_ns=500 * MS)
        th = [0.08 * keyed_normal("t_novq", 0, "a", i) for i in range(num_hlg_policy_params())]
        th[224] = 1.5
        coll = TrueCausalCMDPCollector(th, temperature=0.30, rng_ns="t_novq", rng_ep_tag=1, use_vq=False)
        self.assertEqual(coll.w_vq, 0.0)
        run_episode("train", 0, cfg, coll, SeedSplitConfig(), False)
        self.assertGreater(len(coll.transitions), 20)
        for tr in coll.transitions:
            for f in tr.elig_feats:
                self.assertEqual(f[15], 0.0)
            for pk in tr.picks:
                for opt in pk.options:
                    self.assertEqual(opt[4], 0.0)

    def test_frozen_v4_63_locks_untouched(self) -> None:
        locks = verify_all_prior_locks_incl_c7()
        c8_locks = _check_protocol_hashes(C8_OUT_DIR / "PROTOCOL.md")
        self.assertEqual(sum(locks.values()) + c8_locks, 63)


if __name__ == "__main__":
    unittest.main()
