"""Unit, analytical gradient, lock-preservation, and 6-arm C++17 parity tests for `Lyap-CPPO-PID`."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, sha256_file
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep, _softmax, _softplus
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import make_pure_sla_tighten_cfg
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import (
    HardPLCPredVQHybridV91Policy,
    LinearIdxV91Policy,
    run_standalone_cpp17_stack_v91,
    v91_hyper_vector,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import (
    CPP_V91_LOCKED_SHA256,
    CPP_V91_LOCKED_SRC,
    LYAP_CPPO_NUM_PARAMS,
    LYAP_IDX_PRB,
    LYAP_IDX_VQ,
    LYAP_INPUT_DIM,
    LyapCPPOPIDCausalPolicy,
    ensure_v91_ext_cpp_source,
    lyap_cppo_actor_forward_ue,
    lyap_cppo_fused_ppo_step,
    make_cpp_lyap_cppo_spec,
    run_standalone_cpp17_stack_v91_ext,
    train_lyap_cppo_pid_seed,
    verify_cross_language_grant_parity_v91_ext,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import LIN_V9_DIM
from r20_6g_tsn.std_rl.v9_predvq_core import V9_NUM_PARAMS
from tools.audit_v9_1_rep20 import run_audit_v91_rep20
from tools.verify_cleanroom_v9_1_cert19 import ensure_v91_cpp17_compiled_if_available


def _has_usable_cpp17_compiler() -> bool:
    return ensure_v91_cpp17_compiled_if_available(include_ext=True) is not None


def test_all_370_prior_locks_untouched_and_cpp_source_gen() -> None:
    ext_src = ensure_v91_ext_cpp_source()
    assert ext_src.exists()
    assert sha256_file(CPP_V91_LOCKED_SRC) == CPP_V91_LOCKED_SHA256
    res = run_audit_v91_rep20()
    assert res["status"] == "PASS"
    if (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists():
        assert res["total_locks"] == 370


def test_lyap_cppo_analytical_ppo_gradient_finite_diff() -> None:
    th = [0.06 * math.sin(0.7 * i + 0.3) for i in range(LYAP_CPPO_NUM_PARAMS)]
    th[LYAP_IDX_PRB] = 0.25
    th[LYAP_IDX_VQ] = 1.15
    elig_feats = [
        [0.15 * math.cos(0.4 * j + u) for j in range(LYAP_INPUT_DIM)]
        for u in range(4)
    ]
    opts0 = [(0, 0, 0.90, 0.35, 0.80), (1, 1, 1.00, 0.45, 0.00), (2, 0, 0.75, 0.50, 1.25), (3, 1, 0.85, 0.25, 0.40)]
    opts1 = [(1, 0, 0.95, 0.40, 0.00), (2, 1, 0.80, 0.50, 1.25), (3, 0, 0.88, 0.30, 0.40)]
    temp = 0.65
    adv_n = 0.73
    clip_eps = 0.20
    inv_mb = 0.50
    ent_c = 0.015

    def _eval_obj(theta_v, picks_in):
        prb_w = 0.08 * _softplus(max(-10.0, min(10.0, theta_v[LYAP_IDX_PRB])))
        w_vq = _softplus(max(-10.0, min(10.0, theta_v[LYAP_IDX_VQ])))
        outs = [lyap_cppo_actor_forward_ue(theta_v, f)[1] for f in elig_feats]
        tot = 0.0
        for pk in picks_in:
            logits = []
            for u_idx, pos, sc_f, wn, qg in pk.options:
                l0, l1, lsk = outs[u_idx]
                diff = (l0 if pos == 0 else l1) - lsk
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

    # Build old_log_prob slightly shifted so ratio is strictly inside (1 - eps, 1 + eps)
    picks = [
        _BU4PickStep(options=opts0, chosen_idx=2, old_log_prob=-1.35),
        _BU4PickStep(options=opts1, chosen_idx=0, old_log_prob=-1.10),
    ]
    # Recompute exact baseline old_log_prob at th so ratio = 1.0 (strictly smooth interior point)
    outs0 = [lyap_cppo_actor_forward_ue(th, f)[1] for f in elig_feats]
    pw0 = 0.08 * _softplus(th[LYAP_IDX_PRB])
    wv0 = _softplus(th[LYAP_IDX_VQ])
    exact_picks = []
    for pk in picks:
        lgs = []
        for u_idx, pos, sc_f, wn, qg in pk.options:
            l0, l1, lsk = outs0[u_idx]
            diff = (l0 if pos == 0 else l1) - lsk
            sc = (E3_7_V_MAX * math.tanh(diff / E3_7_V_MAX)) * sc_f - pw0 * wn + wv0 * qg
            lgs.append(sc / temp)
        lgs.append(0.0)
        ps = _softmax(lgs)
        exact_picks.append(_BU4PickStep(options=pk.options, chosen_idx=pk.chosen_idx, old_log_prob=math.log(ps[pk.chosen_idx]) + 0.03))

    ga = [0.0] * LYAP_CPPO_NUM_PARAMS
    lyap_cppo_fused_ppo_step(th, elig_feats, exact_picks, temp, adv_n, clip_eps, inv_mb, ent_c, ga, v_max=E3_7_V_MAX, use_vq=True)

    eps_fd = 1e-6
    max_err = 0.0
    for idx in range(LYAP_CPPO_NUM_PARAMS):
        tp = list(th)
        tm = list(th)
        tp[idx] += eps_fd
        tm[idx] -= eps_fd
        g_fd = (_eval_obj(tp, exact_picks) - _eval_obj(tm, exact_picks)) / (2.0 * eps_fd)
        max_err = max(max_err, abs(ga[idx] - g_fd))
    assert max_err < 1e-6, f"Analytical PPO gradient mismatch: max_err={max_err}"


def test_lyap_cppo_smoke_training_and_multi_scale_rollout() -> None:
    tb, tf, meta = train_lyap_cppo_pid_seed(11, timing_regime="cfg1_colocated_k2", smoke=True)
    assert len(tb) == LYAP_CPPO_NUM_PARAMS and len(tf) == LYAP_CPPO_NUM_PARAMS
    assert len(meta["curve"]) == 2
    tb4, _, _ = train_lyap_cppo_pid_seed(11, timing_regime="cfg4_continuous_nonaligned", smoke=True)
    assert len(tb4) == LYAP_CPPO_NUM_PARAMS

    sc = SeedSplitConfig()
    pol = LyapCPPOPIDCausalPolicy(tb)
    for cfg in (
        make_v4_cell_config(episode_duration_ns=1_000_000_000),
        make_congested_scaled_cell_config("congested_32ue", episode_duration_ns=1_000_000_000),
        make_pure_sla_tighten_cfg(make_v4_cell_config(episode_duration_ns=1_000_000_000)),
    ):
        r = run_episode("train", 0, cfg, pol, sc, allow_cert=False)
        assert 0.0 <= r.class_timely_rate["async_event"] <= 1.0


def test_v91_ext_cpp17_6arm_288_snapshot_parity_and_regression() -> None:
    if not _has_usable_cpp17_compiler():
        print("SKIP C++17 6-arm parity test: no usable C++17 toolchain found.")
        return
    a = V91_FROZEN_ARCH
    hyp = v91_hyper_vector(a)
    th91 = [0.07 * math.sin(i + 1) for i in range(V9_NUM_PARAMS)]
    th91[254] = 0.1
    th91[255] = 1.5
    wl = [0.08 * math.cos(i + 1) for i in range(LIN_V9_DIM)]
    wl[44] = 0.1
    wl[45] = 1.4
    th_ly = [0.06 * math.sin(0.9 * i + 0.5) for i in range(LYAP_CPPO_NUM_PARAMS)]
    th_ly[LYAP_IDX_PRB] = 0.1
    th_ly[LYAP_IDX_VQ] = 1.5

    v91_pairs = [
        ({"arm": "pv91", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th91, "hyper": hyp}, PredVQv91CausalPolicy(th91, arch=a)),
        ({"arm": "lin91", "seed": 11, "kind": "linear_idx_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": wl, "hyper": hyp}, LinearIdxV91Policy(wl, arch=a)),
        ({"arm": "hplc91", "seed": 11, "kind": "hard_plc_predvq_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th91, "hyper": hyp}, HardPLCPredVQHybridV91Policy(th91, arch=a)),
        ({"arm": "novq91", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": 0.15, "theta": th91, "hyper": hyp}, PredVQv91CausalPolicy(th91, mode="no_vq", fixed_risk_s=0.0, arch=a)),
        ({"arm": "bnb", "seed": 11, "kind": "causal_exact_1batch_bnb", "r_min": 3, "r_stress": 5}, CausalExact1BatchBnBv2Policy(r_stress=5)),
    ]
    lyap_pair = (make_cpp_lyap_cppo_spec(th_ly, seed=11), LyapCPPOPIDCausalPolicy(th_ly))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        res = verify_cross_language_grant_parity_v91_ext(v91_pairs, lyap_pair, td_p, arch=a, n_snapshots=48)
        assert res["n_arms_tested"] == 6
        assert res["total_snapshot_checks"] == 288
        assert res["total_mismatches"] == 0

        # Verify bit-identical C++17 rollout vs locked `indep_nr_tsn_stack_sim_v9_1` on `pv91`
        sp_pv = [v91_pairs[0][0]]
        d_orig = run_standalone_cpp17_stack_v91(sp_pv, td_p / "orig.json", ep_start=1016, ep_count=4, regime="cpp_16ue_eesm_bler20")
        d_ext = run_standalone_cpp17_stack_v91_ext(sp_pv, td_p / "ext.json", ep_start=1016, ep_count=4, regime="cpp_16ue_eesm_bler20")
        assert d_orig["results"][0]["ep_met"] == d_ext["results"][0]["ep_met"]
        assert d_orig["results"][0]["ep_aet"] == d_ext["results"][0]["ep_aet"]
        assert d_orig["results"][0]["agg"]["async"] == d_ext["results"][0]["agg"]["async"]


class TestV91ExtLyapCPPO(unittest.TestCase):
    def test_all_370_prior_locks_untouched_and_cpp_source_gen(self) -> None:
        test_all_370_prior_locks_untouched_and_cpp_source_gen()

    def test_lyap_cppo_analytical_ppo_gradient_finite_diff(self) -> None:
        test_lyap_cppo_analytical_ppo_gradient_finite_diff()

    def test_lyap_cppo_smoke_training_and_multi_scale_rollout(self) -> None:
        test_lyap_cppo_smoke_training_and_multi_scale_rollout()

    def test_v91_ext_cpp17_6arm_288_snapshot_parity_and_regression(self) -> None:
        test_v91_ext_cpp17_6arm_288_snapshot_parity_and_regression()


if __name__ == "__main__":
    has_cxx = _has_usable_cpp17_compiler()
    test_all_370_prior_locks_untouched_and_cpp_source_gen()
    test_lyap_cppo_analytical_ppo_gradient_finite_diff()
    test_lyap_cppo_smoke_training_and_multi_scale_rollout()
    test_v91_ext_cpp17_6arm_288_snapshot_parity_and_regression()
    print(f"V9.1 EXT LYAP-CPPO-PID UNIT TESTS: PASS (cpp17_compiled={has_cxx})")
