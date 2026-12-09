"""Unit, analytical finite-difference gradient, and smoke tests for `v9_1_dev64_rl_attrib_and_joint_sens.py`."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep, _softmax, _softplus
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import (
    _PreemptionAuditPolicy,
    build_joint_random_16_archs,
    linear46_actor_fused_ppo_step,
    run_dev64_rl_attrib_and_joint_sens,
    train_attrib_cppo_seed,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import (
    LIN_V9_DIM,
    LIN_V9_PRB_OFF,
    LIN_V9_VQ_OFF,
    linear_v9_forward_ue,
)
from r20_6g_tsn.std_rl.v9_predvq_core import V9_INPUT_DIM, V9_NUM_PARAMS


def test_linear46_analytical_ppo_gradient_finite_diff() -> None:
    w = [0.06 * math.sin(0.7 * i + 0.3) for i in range(LIN_V9_DIM)]
    w[LIN_V9_PRB_OFF] = 0.25
    w[LIN_V9_VQ_OFF] = 1.25
    elig_feats = [
        [0.15 * math.cos(0.4 * j + u) for j in range(V9_INPUT_DIM)]
        for u in range(4)
    ]
    opts0 = [(0, 0, 0.90, 0.35, 0.80), (1, 1, 1.00, 0.45, 0.00), (2, 0, 0.75, 0.50, 1.25), (3, 1, 0.85, 0.25, 0.40)]
    opts1 = [(1, 0, 0.95, 0.40, 0.00), (2, 1, 0.80, 0.50, 1.25), (3, 0, 0.88, 0.30, 0.40)]
    temp = 0.65
    adv_n = 0.73
    clip_eps = 0.20
    inv_mb = 0.50
    ent_c = 0.015

    def _eval_obj(w_v, picks_in):
        prb_w = 0.08 * _softplus(max(-10.0, min(10.0, w_v[LIN_V9_PRB_OFF])))
        w_vq = _softplus(max(-10.0, min(10.0, w_v[LIN_V9_VQ_OFF])))
        dls = [linear_v9_forward_ue(w_v, f) for f in elig_feats]
        tot = 0.0
        for pk in picks_in:
            logits = []
            for u_idx, pos, sc_f, wn, qg in pk.options:
                dl0, dl1 = dls[u_idx]
                diff = dl0 if pos == 0 else dl1
                sc = (E3_7_V_MAX * math.tanh(diff / E3_7_V_MAX)) * sc_f - prb_w * wn + w_vq * qg
                logits.append(sc / temp)
            logits.append(0.0)
            probs = _softmax(logits)
            nlp = math.log(max(1e-12, probs[pk.chosen_idx]))
            ratio = math.exp(nlp - pk.old_log_prob)
            unclipped = ratio * adv_n
            clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio)) * adv_n
            surr = min(unclipped, clipped) if adv_n >= 0.0 else max(unclipped, clipped)
            ent = -sum(p * math.log(max(1e-12, p)) for p in probs)
            tot += inv_mb * (surr + ent_c * ent)
        return tot

    raw_picks = [
        _BU4PickStep(options=opts0, chosen_idx=2, old_log_prob=-1.0),
        _BU4PickStep(options=opts1, chosen_idx=0, old_log_prob=-1.0),
    ]
    dls0 = [linear_v9_forward_ue(w, f) for f in elig_feats]
    pw0 = 0.08 * _softplus(w[LIN_V9_PRB_OFF])
    wv0 = _softplus(w[LIN_V9_VQ_OFF])
    exact_picks = []
    for pk in raw_picks:
        lgs = []
        for u_idx, pos, sc_f, wn, qg in pk.options:
            dl0, dl1 = dls0[u_idx]
            diff = dl0 if pos == 0 else dl1
            sc = (E3_7_V_MAX * math.tanh(diff / E3_7_V_MAX)) * sc_f - pw0 * wn + wv0 * qg
            lgs.append(sc / temp)
        lgs.append(0.0)
        ps = _softmax(lgs)
        exact_picks.append(_BU4PickStep(options=pk.options, chosen_idx=pk.chosen_idx, old_log_prob=math.log(ps[pk.chosen_idx]) + 0.03))

    ga = [0.0] * LIN_V9_DIM
    linear46_actor_fused_ppo_step(w, elig_feats, exact_picks, temp, adv_n, clip_eps, inv_mb, ent_c, ga, v_max=E3_7_V_MAX, use_vq=True)

    eps_fd = 1e-6
    max_err = 0.0
    for idx in range(LIN_V9_DIM):
        wp = list(w)
        wm = list(w)
        wp[idx] += eps_fd
        wm[idx] -= eps_fd
        g_fd = (_eval_obj(wp, exact_picks) - _eval_obj(wm, exact_picks)) / (2.0 * eps_fd)
        max_err = max(max_err, abs(ga[idx] - g_fd))
    assert max_err < 1e-6, f"Analytical Linear-46 PPO gradient mismatch: max_err={max_err}"


def test_joint_16const_random_draws_and_smoke_trainers() -> None:
    draws = build_joint_random_16_archs(n_draws=16, rng_seed=20261210)
    assert len(draws) == 16
    for _k, (mults, _arch) in draws.items():
        assert len(mults) == 16
        assert all(0.79 <= mv <= 1.21 for mv in mults.values())
        assert len({round(mv, 3) for mv in mults.values()}) >= 10

    tb_l, tf_l, _ = train_attrib_cppo_seed(11, "linear46_cppo", smoke=True)
    assert len(tb_l) == LIN_V9_DIM and len(tf_l) == LIN_V9_DIM
    tb_m, tf_m, _ = train_attrib_cppo_seed(11, "mlp255_imm_shaped", smoke=True)
    assert len(tb_m) == V9_NUM_PARAMS and len(tf_m) == V9_NUM_PARAMS
    tb_u, tf_u, _ = train_attrib_cppo_seed(11, "mlp255_imm_unshaped", smoke=True)
    assert len(tb_u) == V9_NUM_PARAMS and len(tf_u) == V9_NUM_PARAMS

    # Verify _PreemptionAuditPolicy is 100% bit-identical in grant decisions to PredVQv91CausalPolicy
    cfg = make_v4_cell_config(episode_duration_ns=1_000_000_000)
    sc = SeedSplitConfig()
    r_ref = run_episode("train", 0, cfg, PredVQv91CausalPolicy(tb_m, arch=V91_FROZEN_ARCH), sc, allow_cert=False)
    pol_aud = _PreemptionAuditPolicy(tb_m, arch=V91_FROZEN_ARCH)
    r_aud = run_episode("train", 0, cfg, pol_aud, sc, allow_cert=False)
    assert r_ref.decision_trace_sha256 == r_aud.decision_trace_sha256
    assert pol_aud.total_comp_u0 > 0


class TestV91Dev64RLAttrib(unittest.TestCase):
    def test_linear46_analytical_ppo_gradient_finite_diff(self) -> None:
        test_linear46_analytical_ppo_gradient_finite_diff()

    def test_joint_16const_random_draws_and_smoke_trainers(self) -> None:
        test_joint_16const_random_draws_and_smoke_trainers()


if __name__ == "__main__":
    test_linear46_analytical_ppo_gradient_finite_diff()
    test_joint_16const_random_draws_and_smoke_trainers()
    print("V9.1 DEV64 RL ATTRIB & JOINT16 UNIT TESTS: PASS")
