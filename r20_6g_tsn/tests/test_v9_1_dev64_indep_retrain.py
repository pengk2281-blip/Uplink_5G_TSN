"""Unit and smoke tests for `v9_1_dev64_indep_retrain_and_joint64.py`."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import PredVQv91NativeC99Policy
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_dev64_indep_retrain_and_joint64 import (
    INDEP_RETRAIN_SEEDS_10,
    WILKS_JOINT_DRAWS_64,
    build_seed_episode_permutation,
    train_indep_retrain_v91_seed,
    wilks_order_stat_coverage,
)
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import build_joint_random_16_archs
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_predvq_core import V9_NUM_PARAMS
from tools.audit_v9_1_dev64_indep_retrain import run_audit_v91_dev64_indep_retrain
from tools.verify_cleanroom_v9_1_cert19 import ensure_v9_c99_compiled_if_available


def test_disjoint_seeds_permuted_episodes_and_wilks64() -> None:
    assert len(INDEP_RETRAIN_SEEDS_10) == 10
    assert len(set(INDEP_RETRAIN_SEEDS_10)) == 10
    assert set(INDEP_RETRAIN_SEEDS_10).isdisjoint(set(E3_SEEDS_10))

    p0 = build_seed_episode_permutation(INDEP_RETRAIN_SEEDS_10[0], 912)
    p1 = build_seed_episode_permutation(INDEP_RETRAIN_SEEDS_10[1], 912)
    assert len(p0) == 912 and sorted(p0) == list(range(912))
    assert p0 != list(range(912))
    assert p0[:16] != p1[:16]

    cov64 = wilks_order_stat_coverage(WILKS_JOINT_DRAWS_64, 0.95)
    assert cov64 > 0.96, f"Expected >96% Wilks 95th-percentile coverage for 64 draws, got {cov64}"

    draws16 = build_joint_random_16_archs(n_draws=16, rng_seed=20261210)
    draws64 = build_joint_random_16_archs(n_draws=64, rng_seed=20261210)
    assert len(draws64) == 64
    for k16 in draws16:
        assert draws64[k16][0] == draws16[k16][0], "First 16 draws of 64-draw suite must deterministically match Joint-16!"

    tb, tf, meta = train_indep_retrain_v91_seed(INDEP_RETRAIN_SEEDS_10[0], smoke=True)
    assert len(tb) == V9_NUM_PARAMS and len(tf) == V9_NUM_PARAMS
    assert meta["zero_fallback_verified"] is True

    if ensure_v9_c99_compiled_if_available() is not None:
        cfg = make_v4_cell_config(episode_duration_ns=1_000_000_000)
        sc = SeedSplitConfig()
        r_py = run_episode("train", 0, cfg, PredVQv91CausalPolicy(tb, arch=V91_FROZEN_ARCH), sc, allow_cert=False)
        r_c = run_episode("train", 0, cfg, PredVQv91NativeC99Policy(tb, arch=V91_FROZEN_ARCH), sc, allow_cert=False)
        assert r_py.decision_trace_sha256 == r_c.decision_trace_sha256


def test_locked_indep_retrain_audit_invariants() -> None:
    res = run_audit_v91_dev64_indep_retrain()
    assert res["status"] == "PASS"


class TestV91Dev64IndepRetrain(unittest.TestCase):
    def test_disjoint_seeds_permuted_episodes_and_wilks64(self) -> None:
        test_disjoint_seeds_permuted_episodes_and_wilks64()

    def test_locked_indep_retrain_audit_invariants(self) -> None:
        test_locked_indep_retrain_audit_invariants()


if __name__ == "__main__":
    test_disjoint_seeds_permuted_episodes_and_wilks64()
    test_locked_indep_retrain_audit_invariants()
    print("V9.1 DEV64 INDEP RETRAIN & JOINT64 UNIT TESTS: PASS")
