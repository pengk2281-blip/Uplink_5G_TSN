"""Unit & Integration Tests for `v8` HARQ-Survival Predictive Virtual Queue (`PredVQ-RL`), ISO C99, & C++17 Stack."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.std_rl.v7_3_surgical_core import LGQP_AGENT_PARAM_DIM, LGQPQMix2TierPolicy
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import (
    HardPLCPredVQHybridPolicy,
    LIN_V8_DIM,
    LinearIdxV8Policy,
    PredVQv8NativeC99Policy,
    compile_v8_c99_kernel,
    compile_v8_cpp_stack,
    load_v8_c99_lib,
    verify_cross_language_grant_parity_v8,
)
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import V8_LOCK_PATH, verify_all_313_prior_locks_untouched
from r20_6g_tsn.std_rl.v8_predvq_core import (
    ParametricTimingModel,
    PredVQCausalPolicy,
    V8_NUM_PARAMS,
    compute_predvq_terms,
    make_timing_regime_cell_config,
)


def test_parametric_timing_recovers_prop1_and_split_mac() -> None:
    tm1 = ParametricTimingModel.from_cell_config(make_timing_regime_cell_config("cfg1_colocated_k2"))
    assert tm1.kappa_u0 == 1 and tm1.kappa_u1 == 2
    assert abs(tm1.tau_u0_1retx_ms - 14.60) < 1e-9
    assert abs(tm1.deliv_u0_ms - 4.30) < 1e-9
    assert abs(tm1.fb_rtt_anom_ms - 2.50) < 1e-9

    tm2 = ParametricTimingModel.from_cell_config(make_timing_regime_cell_config("cfg2_splitmac_k3"))
    assert tm2.kappa_u0 == 2 and tm2.kappa_u1 == 3
    assert abs(tm2.tau_u0_1retx_ms - 19.60) < 1e-9
    assert abs(tm2.fb_rtt_anom_ms - 7.50) < 1e-9

    # Last-chance `rem_ms = 4.50 ms` has 1 attempt in `U0` and 0 in `U1`
    n0, p0 = tm1.slot_attempts_and_miss_prob(128, 4.50, 200, 200, 200, False, 0.10, 0.25, 0)
    n1, p1 = tm1.slot_attempts_and_miss_prob(128, 4.50, 200, 200, 200, False, 0.10, 0.25, 1)
    assert n0 == 1 and abs(p0 - 0.10) < 1e-9
    assert n1 == 0 and abs(p1 - 1.00) < 1e-9

    # Multi-TB cell-edge Vision (`1326 B` Short-BSR, `cap_full = 245 B` MCS 1, `cap_bar = 720 B` MCS 6, `rem_ms = 29.5 ms`)
    # MUST remain feasible (`n_att >= 1`), NOT falsely flagged uncompletable!
    nm0, pm0 = tm1.slot_attempts_and_miss_prob(1326, 29.50, 245, 245, 720, False, 0.20, 0.25, 0)
    assert nm0 >= 1 and pm0 < 0.50


def test_predvq_monotonicity_and_cliff_discrimination() -> None:
    # 1. At `risk_s = 0.0`, `PredVQ` reduces identically to settled VQ (`0` predictive lookahead)
    q0_s0, q1_s0, _, _ = compute_predvq_terms(True, 0.98, 0.0, 1.0, 2, 0.0025, 1, 0.10, 0.10, True, True, 0.0, 0.85)
    assert abs(q0_s0) < 1e-12 and abs(q1_s0) < 1e-12

    # 2. Deferrable fresh packet (`pi_skip = 0.10`) vs imminent deadline cliff (`pi_skip = 1.0`), strictly monotonic in `risk_s`!
    q0_def, q1_def, _, _ = compute_predvq_terms(True, 0.98, 0.4, 0.70, 2, 0.0025, 1, 0.10, 0.10, True, True, 1.00, 0.85)
    q0_clf_lo, _, _, _ = compute_predvq_terms(True, 0.95, 0.4, 0.70, 1, 0.15, 0, 1.0, 1.0, True, False, 1.00, 0.85)
    q0_clf_hi, _, _, _ = compute_predvq_terms(True, 0.95, 0.4, 0.70, 1, 0.15, 0, 1.0, 1.0, True, False, 1.70, 0.85)
    assert q0_def > q1_def
    assert q0_clf_lo > q0_def
    assert q0_clf_hi > q0_clf_lo

    # 3. Non-final multi-TB fragment with `>= 2` attempts in `U1` prefers `U1` (`g_u1 = 1.0 > g_u0 = 0.85`)
    qf0, qf1, _, _ = compute_predvq_terms(True, 0.95, 1.0, 1.0, 3, 0.01, 2, 0.02, 0.02, False, False, 0.0, 0.85)
    assert abs(qf0 - 0.85) < 1e-12 and abs(qf1 - 1.0) < 1e-12


def test_c99_bit_identity_and_cpp17_grant_parity() -> None:
    compile_v8_c99_kernel()
    compile_v8_cpp_stack()
    lib = load_v8_c99_lib()
    assert lib.predvq_v8_sizeof_ctx() == 2048

    th = [0.06 * math.sin(i + 1) for i in range(V8_NUM_PARAMS)]
    th[244] = 0.0
    th[245] = 1.45
    import pickle
    c99_unpickled = pickle.loads(pickle.dumps(PredVQv8NativeC99Policy(th, "c99_pkl")))
    sc = SeedSplitConfig()
    for cfg in (make_v4_cell_config(2_000_000_000), make_scaled_cell_config("bw40_32ue", 2_000_000_000)):
        rp = run_episode("dev", 1016, cfg, PredVQCausalPolicy(th, "py"), sc, False)
        rc = run_episode("dev", 1016, cfg, c99_unpickled, sc, False)
        assert rp.decision_trace_sha256 == rc.decision_trace_sha256

    lw = [0.05 * math.cos(i + 1) for i in range(LIN_V8_DIM)]
    lw[42] = 0.0
    lw[43] = 1.45
    qm_th = [0.04 * math.sin(i + 2) for i in range(LGQP_AGENT_PARAM_DIM)]
    qm_th[-1] = 1.1
    arms = [
        ({"arm": "PredVQ", "seed": 11, "kind": "predvq_v8_mlp", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th}, PredVQCausalPolicy(th, "p1")),
        ({"arm": "NoVQ", "seed": 11, "kind": "predvq_v8_mlp", "use_vq": False, "mode_code": 2, "mask_class_id": 1, "fixed_risk_s": 1.0, "eta_pred": 0.15, "theta": th}, PredVQCausalPolicy(th, "p2", mode="no_vq")),
        ({"arm": "Lin44", "seed": 11, "kind": "linear_idx_v8", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": lw}, LinearIdxV8Policy(lw, "p3")),
        ({"arm": "HardPLC", "seed": 11, "kind": "hard_plc_predvq_v8", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th}, HardPLCPredVQHybridPolicy(th, "p4")),
        ({"arm": "BnB", "seed": 1, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]}, CausalExact1BatchBnBv2Policy(r_stress=5)),
        ({"arm": "QMIX", "seed": 11, "kind": "lgqp_qmix_2tier", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": qm_th}, LGQPQMix2TierPolicy(qm_th, "p5")),
        ({"arm": "CGPF", "seed": 1, "kind": "cg_type1_pf", "use_vq": False, "r_min": -1, "r_stress": -1}, CGType1PFBaseline()),
    ]
    with tempfile.TemporaryDirectory() as td:
        res = verify_cross_language_grant_parity_v8(arms, Path(td), n_snapshots=16)
        assert res["total_mismatches"] == 0


def test_prior_313_locks_and_v8_audit_if_frozen() -> None:
    prior = verify_all_313_prior_locks_untouched()
    assert prior["total"] == 313
    if V8_LOCK_PATH.exists():
        from tools.audit_v8_predvq_cert18 import run_audit_v8
        out = run_audit_v8()
        assert out["status"] == "PASS"


class TestV8PredVQClosure(unittest.TestCase):
    def test_timing(self) -> None:
        test_parametric_timing_recovers_prop1_and_split_mac()

    def test_monotonicity(self) -> None:
        test_predvq_monotonicity_and_cliff_discrimination()

    def test_c99_and_cpp17(self) -> None:
        test_c99_bit_identity_and_cpp17_grant_parity()

    def test_locks(self) -> None:
        test_prior_313_locks_and_v8_audit_if_frozen()


if __name__ == "__main__":
    unittest.main()
