"""Unit tests for Stage E3: exact PPO analytical gradients, feature ablation masks, causality."""
from __future__ import annotations

import unittest

from r20_6g_tsn.hetero_vq.config import MS, PERIOD_NS, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.physics import AppMessage, InFCorrelatedChannel, generate_workload, keyed_normal
from r20_6g_tsn.hetero_vq.ppo_lagrangian import (
    CRITIC_IN_DIM,
    _PickStep,
    actor_batch_backward_add,
    critic_backward_add,
    critic_forward,
    evaluate_batch_logprob_and_entropy,
    num_critic_params,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import (
    INPUT_DIM,
    VALID_ABLATION_MODES,
    VQGuidedNeuralPolicy,
    extract_causal_features,
    num_policy_params,
)


class TestHeteroVQE3(unittest.TestCase):
    def test_actor_analytical_gradient_matches_finite_diff(self) -> None:
        dim = num_policy_params()
        theta = [0.25 * keyed_normal("grad_test", 1, d) for d in range(dim)]
        elig_feats = [
            [0.3 * keyed_normal("grad_feat", u, i) for i in range(INPUT_DIM)]
            for u in range(4)
        ]
        picks = [
            _PickStep(
                options=[(0, 0, 1.0, 0.25), (1, 0, 0.7, 0.8), (2, 1, 1.0, 0.35), (3, 1, 0.55, 1.0)],
                chosen_idx=2,
                old_log_prob=-1.0,
            ),
            _PickStep(
                options=[(0, 0, 1.0, 0.25), (1, 1, 0.7, 0.65)],
                chosen_idx=2,  # STOP
                old_log_prob=-0.8,
            ),
        ]
        temp = 0.45
        w_lp = 1.35
        w_ent = 0.08

        grads = [0.0] * dim
        actor_batch_backward_add(theta, elig_feats, picks, temp, w_lp, w_ent, grads)

        eps = 1e-6
        max_err = 0.0
        for d in range(dim):
            tp = list(theta)
            tm = list(theta)
            tp[d] += eps
            tm[d] -= eps
            lp_p, ent_p = evaluate_batch_logprob_and_entropy(tp, elig_feats, picks, temp)
            lp_m, ent_m = evaluate_batch_logprob_and_entropy(tm, elig_feats, picks, temp)
            num_g = ((w_lp * lp_p + w_ent * ent_p) - (w_lp * lp_m + w_ent * ent_m)) / (2.0 * eps)
            max_err = max(max_err, abs(grads[d] - num_g))

        self.assertLess(max_err, 1e-5, f"Actor gradient mismatch: max_err={max_err}")

    def test_critic_analytical_gradient_matches_finite_diff(self) -> None:
        dim = num_critic_params()
        phi = [0.2 * keyed_normal("c_grad", 1, d) for d in range(dim)]
        gfeat = [0.4 * keyed_normal("c_feat", 1, i) for i in range(CRITIC_IN_DIM)]
        target = 1.75

        _, v0 = critic_forward(phi, gfeat)
        grads = [0.0] * dim
        critic_backward_add(phi, gfeat, 2.0 * (v0 - target), grads)

        eps = 1e-6
        max_err = 0.0
        for d in range(dim):
            pp = list(phi)
            pm = list(phi)
            pp[d] += eps
            pm[d] -= eps
            vp = critic_forward(pp, gfeat)[1]
            vm = critic_forward(pm, gfeat)[1]
            num_g = ((vp - target) ** 2 - (vm - target) ** 2) / (2.0 * eps)
            max_err = max(max_err, abs(grads[d] - num_g))

        self.assertLess(max_err, 1e-5, f"Critic gradient mismatch: max_err={max_err}")

    def test_ablation_modes_mask_exact_indices(self) -> None:
        cfg = make_v4_cell_config(1_000 * MS)
        ch = InFCorrelatedChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
        ledger = HeteroVQLedger(cfg)
        cut_ns = 10 * PERIOD_NS + 500_000
        ledger.sync_all(cut_ns)
        ledger.ues[4].vq_sla_debt = 1.25
        ledger.ues[4].vq_starvation = 2.4

        f_full = extract_causal_features(4, 6, 2, 10, cut_ns, ledger, ch, cfg, True, "full")
        f_novq = extract_causal_features(4, 6, 2, 10, cut_ns, ledger, ch, cfg, True, "no_vq")
        f_sla = extract_causal_features(4, 6, 2, 10, cut_ns, ledger, ch, cfg, True, "vq_sla_only")
        f_nogate = extract_causal_features(4, 6, 2, 10, cut_ns, ledger, ch, cfg, True, "no_tsn_gate_feat")
        f_nofade = extract_causal_features(4, 6, 2, 10, cut_ns, ledger, ch, cfg, True, "no_fade_feat")

        self.assertEqual(f_novq[15], 0.0)
        self.assertEqual(f_novq[16], 0.0)
        self.assertGreater(f_sla[15], 0.0)
        self.assertEqual(f_sla[16], 0.0)
        self.assertEqual(f_nogate[11:15], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(f_nofade[6], 0.0)
        # Non-masked indices stay identical
        for i in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 17):
            self.assertEqual(f_full[i], f_novq[i])
            self.assertEqual(f_full[i], f_nogate[i])
            self.assertEqual(f_full[i], f_nofade[i])

    def test_all_ablation_modes_zero_future_leakage(self) -> None:
        cfg = make_v4_cell_config(1_000 * MS)
        base_msgs = generate_workload("dev", 1001, cfg)
        base_ch = InFCorrelatedChannel("dev", 1001, cfg.num_ues, cfg.total_batches, cfg.channel)
        stop_batches = 40
        future_cut = stop_batches * PERIOD_NS
        mut_msgs = [m for m in base_msgs if m.born_ns <= future_cut]
        mut_msgs.append(
            AppMessage(99999, 8, "async_event", 999, future_cut + 2 * MS, future_cut + 17 * MS, 400)
        )
        mut_ch = InFCorrelatedChannel("dev", 1001, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = cfg.channel.min_mcs

        theta = [0.05] * num_policy_params()
        for mode in VALID_ABLATION_MODES:
            pol = VQGuidedNeuralPolicy(theta, use_vq=(mode != "no_vq"), ablation_mode=mode)
            r1 = run_episode("dev", 1001, cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches)
            r2 = run_episode("dev", 1001, cfg, pol, custom_messages=mut_msgs, custom_channel=mut_ch, max_batches=stop_batches)
            self.assertEqual(r1.decision_trace_sha256, r2.decision_trace_sha256, f"leakage in {mode}")


if __name__ == "__main__":
    unittest.main()
