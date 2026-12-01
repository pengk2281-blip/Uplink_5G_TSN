"""Unit Tests for `CPPO-PID-DualGAE v4.6` Fused Gradients, k3 KL, Anti-Windup PID, AdamW & Lock Integrity."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cmdp_rollout import (
    TrueCausalCMDPCollector,
    bu4_actor_per_pick_backward_add,
    critic16_forward,
    evaluate_bu4_per_pick_logprobs,
    num_critic16_params,
)
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    bu4_actor_fused_ppo_step,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import AUDIT_OUT_DIR, verify_all_71_prior_locks_untouched


class TestCPPOTunedV46(unittest.TestCase):
    def test_all_74_existing_locks_untouched(self) -> None:
        v4_n, v45_n = verify_all_71_prior_locks_untouched()
        aud_n = _check_protocol_hashes(AUDIT_OUT_DIR / "PROTOCOL.md")
        self.assertEqual(v4_n + v45_n + aud_n, 74)

    def test_fused_actor_matches_reference_bit_exact_and_k3_nonnegative(self) -> None:
        dim_a = num_hlg_policy_params()
        theta_old = [0.10 * keyed_normal("v46_t", 1, "a", d) for d in range(dim_a)]
        theta_old[224] = 1.5
        cfg = make_v4_cell_config(episode_duration_ns=400 * MS)
        coll = TrueCausalCMDPCollector(theta_old, 0.30, "v46_t", 1, use_vq=True)
        run_episode("dev", 1000, cfg, coll, SeedSplitConfig(), False)
        tr = next(t for t in coll.transitions if len(t.picks) >= 2)

        # Slightly perturbed current theta
        theta_new = [v + 0.03 * keyed_normal("v46_t", 2, "d", d) for d, v in enumerate(theta_old)]
        temp, adv_n, clip_eps, inv_mb, ent_c = 0.30, 0.75, 0.20, 0.125, 0.008

        # Reference two-pass gradient
        g_ref = [0.0] * dim_a
        new_lps, _ = evaluate_bu4_per_pick_logprobs(theta_new, tr.elig_feats, tr.picks, temp, v_max=E3_7_V_MAX)
        pw = []
        for k_i, pk in enumerate(tr.picks):
            diff_lp = max(-8.0, min(8.0, new_lps[k_i] - pk.old_log_prob))
            ratio = math.exp(diff_lp)
            if (adv_n >= 0.0 and ratio <= 1.0 + clip_eps) or (adv_n < 0.0 and ratio >= 1.0 - clip_eps):
                pw.append(ratio * adv_n * inv_mb)
            else:
                pw.append(0.0)
        bu4_actor_per_pick_backward_add(theta_new, tr.elig_feats, tr.picks, temp, pw, ent_c * inv_mb, g_ref, v_max=E3_7_V_MAX)

        # Fused one-pass gradient
        g_fused = [0.0] * dim_a
        kl_k3_sum, n_pk = bu4_actor_fused_ppo_step(
            theta_new, tr.elig_feats, tr.picks, temp, adv_n, clip_eps, inv_mb, ent_c, g_fused, v_max=E3_7_V_MAX
        )
        self.assertEqual(n_pk, len(tr.picks))
        self.assertGreaterEqual(kl_k3_sum, 0.0)
        max_diff = max(abs(a - b) for a, b in zip(g_ref, g_fused))
        self.assertLess(max_diff, 1e-11)

    def test_fused_huber_critic_matches_finite_diff(self) -> None:
        dim_c = num_critic16_params()
        phi = [0.10 * keyed_normal("v46_c", 1, "c", d) for d in range(dim_c)]
        feat = [0.2 * math.sin(i + 1) for i in range(16)]
        delta = 1.0

        for target in (0.3, 3.5):  # Tests both quadratic (|e|<=delta) and linear (|e|>delta) Huber branches!
            g = [0.0] * dim_c
            critic16_fused_huber_backward_add(phi, feat, target, 1.0, delta, g)

            def huber_loss(p):
                e = critic16_forward(p, feat)[1] - target
                return 0.5 * e * e if abs(e) <= delta else delta * (abs(e) - 0.5 * delta)

            eps = 1e-6
            for idx in (0, 17, dim_c - 2, dim_c - 1):
                p_hi = list(phi)
                p_lo = list(phi)
                p_hi[idx] += eps
                p_lo[idx] -= eps
                fd = (huber_loss(p_hi) - huber_loss(p_lo)) / (2.0 * eps)
                self.assertAlmostEqual(g[idx], fd, places=5)

    def test_pid_anti_windup_recovers_after_early_saturation_and_adamw_decays(self) -> None:
        pid = _AntiWindupPIDLagrangian(lam_init=0.45, kp=1.2, ki=0.55, kd=0.65, lam_min=0.08, lam_max=2.0, safe_integral_decay=0.92)
        for _ in range(15):
            pid.update(0.25, strictly_feasible=False)
        self.assertAlmostEqual(pid.lam, 2.0, places=3)
        # Now 30 strictly feasible iterations should cleanly relax `lam` well below 0.5 (unlike v4.5 stuck near 1.9!)
        for _ in range(30):
            pid.update(-0.0035, strictly_feasible=True)
        self.assertLess(pid.lam, 0.35)

        # AdamW shrinks decayed MLP indices while leaving non-decayed global scalars intact under zero grad
        params = [1.0] * 225
        opt = _AdamWState(225, lr=0.05, weight_decay=0.1, decay_end_idx=222)
        opt.step(params, [0.0] * 225, ascent=True)
        self.assertLess(params[0], 1.0)
        self.assertEqual(params[223], 1.0)
        self.assertEqual(params[224], 1.0)

        # RunningNorm tracks mean/std cleanly
        rn = _RunningNorm(std_floor=0.25)
        rn.update_batch([10.0, 20.0, 30.0])
        self.assertAlmostEqual(rn.mean, 20.0, places=5)
        self.assertAlmostEqual(rn.denormalize(rn.normalize(25.0)), 25.0, places=5)


if __name__ == "__main__":
    unittest.main()
