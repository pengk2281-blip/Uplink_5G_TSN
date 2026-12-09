"""Unit, bit-identity, cross-language parity, and lock-preservation tests for PredVQ-RL v9.1."""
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

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import make_pure_sla_tighten_cfg
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import (
    HardPLCPredVQHybridV91Policy,
    LinearIdxV91Policy,
    PredVQv91NativeC99Policy,
    v91_hyper_vector,
    verify_cross_language_grant_parity_v91,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_DEV104_EPISODES, V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_predvq_core import (
    PredVQv91CausalPolicy,
    train_v91_policy_seed,
)
from tools.verify_cleanroom_v9_1_cert19 import (
    ensure_v91_cpp17_compiled_if_available,
    ensure_v9_c99_compiled_if_available,
)
from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import LIN_V9_DIM, load_v9_c99_lib
from r20_6g_tsn.std_rl.v9_dev104_study import verify_all_326_prior_locks_untouched
from r20_6g_tsn.std_rl.v9_predvq_core import V9_NUM_PARAMS, backlog_tightness_weight, contract_tightness_weight


def test_prior_326_locks_untouched_and_disjoint_slice() -> None:
    if (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists():
        locks = verify_all_326_prior_locks_untouched()
        assert locks["total"] == 326
    assert V91_DEV104_EPISODES == tuple(range(1604, 1708))
    assert len(V91_DEV104_EPISODES) == 104


def test_v91_lyapunov_split_contract_weight() -> None:
    a = V91_FROZEN_ARCH.to_v9_compat()
    assert abs(contract_tightness_weight(0.90, True, 0.50) - 0.45) < 0.01
    assert backlog_tightness_weight(0.90, a) == 1.0
    assert abs(contract_tightness_weight(0.98, True, 0.50) - 1.0) < 1e-9
    assert abs(contract_tightness_weight(0.99, True, 0.50) - math.sqrt(2.0)) < 1e-6


def test_v91_c99_bit_identity_and_static_ram() -> None:
    cc = ensure_v9_c99_compiled_if_available()
    if cc is None:
        print("SKIP C99 bit-identity test: no C compiler (gcc/clang) found on PATH.")
        return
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
        r_py = run_episode("train", 0, cfg, PredVQv91CausalPolicy(th, arch=V91_FROZEN_ARCH), sc, False)
        r_c = run_episode("train", 0, cfg, PredVQv91NativeC99Policy(th, arch=V91_FROZEN_ARCH), sc, False)
        assert r_py.decision_trace_sha256 == r_c.decision_trace_sha256


def _has_usable_cpp17_compiler() -> bool:
    return ensure_v91_cpp17_compiled_if_available(include_ext=False) is not None


def test_v91_cpp17_zero_snapshot_mismatches() -> None:
    if not _has_usable_cpp17_compiler():
        print("SKIP C++17 snapshot parity test: no usable C++17 toolchain found.")
        return
    a = V91_FROZEN_ARCH
    hyp = v91_hyper_vector(a)
    th = [0.07 * math.sin(i + 1) for i in range(V9_NUM_PARAMS)]
    th[254] = 0.1
    th[255] = 1.5
    wl = [0.08 * math.cos(i + 1) for i in range(LIN_V9_DIM)]
    wl[44] = 0.1
    wl[45] = 1.4
    pairs = [
        ({"arm": "pv91", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th, "hyper": hyp}, PredVQv91CausalPolicy(th, arch=a)),
        ({"arm": "lin91", "seed": 11, "kind": "linear_idx_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": wl, "hyper": hyp}, LinearIdxV91Policy(wl, arch=a)),
        ({"arm": "hplc91", "seed": 11, "kind": "hard_plc_predvq_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": th, "hyper": hyp}, HardPLCPredVQHybridV91Policy(th, arch=a)),
        ({"arm": "novq91", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": 0.15, "theta": th, "hyper": hyp}, PredVQv91CausalPolicy(th, mode="no_vq", fixed_risk_s=0.0, arch=a)),
        ({"arm": "bnb", "seed": 11, "kind": "causal_exact_1batch_bnb", "r_min": 3, "r_stress": 5}, CausalExact1BatchBnBv2Policy(r_stress=5)),
    ]
    with tempfile.TemporaryDirectory() as td:
        res = verify_cross_language_grant_parity_v91(pairs, Path(td), arch=a, n_snapshots=24)
    assert res["total_mismatches"] == 0


def test_v91_smoke_zero_fallback() -> None:
    tb, tf, meta = train_v91_policy_seed(11, arch=V91_FROZEN_ARCH, smoke=True)
    assert len(tb) == V9_NUM_PARAMS and len(tf) == V9_NUM_PARAMS
    assert meta["zero_fallback_verified"] is True


class TestV91PredVQDev(unittest.TestCase):
    def test_prior_326_locks_untouched_and_disjoint_slice(self) -> None:
        test_prior_326_locks_untouched_and_disjoint_slice()

    def test_v91_lyapunov_split_contract_weight(self) -> None:
        test_v91_lyapunov_split_contract_weight()

    def test_v91_smoke_zero_fallback(self) -> None:
        test_v91_smoke_zero_fallback()

    def test_v91_c99_bit_identity_and_static_ram(self) -> None:
        test_v91_c99_bit_identity_and_static_ram()

    def test_v91_cpp17_zero_snapshot_mismatches(self) -> None:
        test_v91_cpp17_zero_snapshot_mismatches()


if __name__ == "__main__":
    has_c = ensure_v9_c99_compiled_if_available() is not None
    has_cxx = _has_usable_cpp17_compiler()
    test_prior_326_locks_untouched_and_disjoint_slice()
    test_v91_lyapunov_split_contract_weight()
    test_v91_smoke_zero_fallback()
    test_v91_c99_bit_identity_and_static_ram()
    test_v91_cpp17_zero_snapshot_mismatches()
    print(f"V9.1 UNIT TESTS: PASS (c99_compiled={has_c}, cpp17_compiled={has_cxx})")
