"""Unit, bit-identity, cross-language parity, and lock-preservation tests for PredVQ-RL v9."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import make_pure_sla_tighten_cfg
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import (
    HardPLCPredVQHybridV9Policy,
    LIN_V9_DIM,
    LinearIdxV9Policy,
    PredVQv9NativeC99Policy,
    compile_v9_c99_kernel,
    load_v9_c99_lib,
    verify_cross_language_grant_parity_v9,
)
from r20_6g_tsn.std_rl.v9_dev104_study import V9_FROZEN_ARCH, verify_all_326_prior_locks_untouched
from r20_6g_tsn.std_rl.v9_predvq_core import (
    PredVQv9CausalPolicy,
    V9_NUM_PARAMS,
    backlog_tightness_weight,
    contract_tightness_weight,
    train_v9_policy_seed,
)


def test_prior_326_locks_untouched() -> None:
    locks = verify_all_326_prior_locks_untouched()
    assert locks["total"] == 326


def test_v9_lyapunov_contract_weights() -> None:
    a = V9_FROZEN_ARCH
    # Loose 90% flow: proactive pert weight < 1.0, realized backlog weight >= 1.0 (Lyapunov stability invariant)
    assert abs(contract_tightness_weight(0.90, True, 0.50) - 0.45) < 0.01
    assert backlog_tightness_weight(0.90, a) == 1.0
    # Tight 98% flow: both 1.0
    assert abs(contract_tightness_weight(0.98, True, 0.50) - 1.0) < 1e-9
    assert abs(backlog_tightness_weight(0.98, a) - 1.0) < 1e-9
    # Tightened 99% flow: both ~1.414
    assert abs(contract_tightness_weight(0.99, True, 0.50) - math.sqrt(2.0)) < 1e-6
    assert abs(backlog_tightness_weight(0.99, a) - math.sqrt(2.0)) < 1e-6


def test_v9_c99_bit_identity_and_static_ram() -> None:
    compile_v9_c99_kernel()
    lib = load_v9_c99_lib()
    assert 1500 <= int(lib.predvq_v9_sizeof_ctx()) <= 2500
    th = [0.07 * math.sin(i + 1) for i in range(V9_NUM_PARAMS)]
    th[254] = 0.1
    th[255] = 1.5
    sc = SeedSplitConfig()
    for cfg in (
        make_v4_cell_config(),
        make_congested_scaled_cell_config("congested_32ue"),
        make_pure_sla_tighten_cfg(make_v4_cell_config()),
    ):
        r_py = run_episode("train", 0, cfg, PredVQv9CausalPolicy(th, arch=V9_FROZEN_ARCH), sc, False)
        r_c = run_episode("train", 0, cfg, PredVQv9NativeC99Policy(th, arch=V9_FROZEN_ARCH), sc, False)
        assert r_py.decision_trace_sha256 == r_c.decision_trace_sha256


def test_v9_cpp17_zero_snapshot_mismatches() -> None:
    a = V9_FROZEN_ARCH
    hyp = [1.0, 1.0, 0.0, 1.0, 0.5, 0.9, 3.0, 1.35, 0.65, 0.5, 1.0, 3.0, 2.25]
    th = [0.07 * math.sin(i + 1) for i in range(V9_NUM_PARAMS)]
    th[254] = 0.1
    th[255] = 1.5
    wl = [0.08 * math.cos(i + 1) for i in range(LIN_V9_DIM)]
    wl[44] = 0.1
    wl[45] = 1.4
    pairs = [
        ({"arm": "pv9", "seed": 11, "kind": "predvq_v9_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th, "hyper": hyp}, PredVQv9CausalPolicy(th, arch=a)),
        ({"arm": "lin9", "seed": 11, "kind": "linear_idx_v9", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": wl, "hyper": hyp}, LinearIdxV9Policy(wl, arch=a)),
        ({"arm": "hplc9", "seed": 11, "kind": "hard_plc_predvq_v9", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th, "hyper": hyp}, HardPLCPredVQHybridV9Policy(th, arch=a)),
        ({"arm": "novq9", "seed": 11, "kind": "predvq_v9_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": 0.15, "theta": th, "hyper": hyp}, PredVQv9CausalPolicy(th, mode="no_vq", fixed_risk_s=0.0, arch=a)),
        ({"arm": "bnb", "seed": 11, "kind": "causal_exact_1batch_bnb", "r_min": 3, "r_stress": 5}, CausalExact1BatchBnBv2Policy(r_stress=5)),
    ]
    with tempfile.TemporaryDirectory() as td:
        res = verify_cross_language_grant_parity_v9(pairs, Path(td), arch=a, n_snapshots=24)
    assert res["total_mismatches"] == 0


def test_v9_smoke_zero_fallback() -> None:
    tb, tf, meta = train_v9_policy_seed(11, arch=V9_FROZEN_ARCH, smoke=True)
    assert len(tb) == V9_NUM_PARAMS and len(tf) == V9_NUM_PARAMS
    assert meta["zero_fallback_verified"] is True
