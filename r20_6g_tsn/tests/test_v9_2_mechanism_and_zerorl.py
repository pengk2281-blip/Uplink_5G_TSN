"""Unit tests for v9.2 budget-matched zero-RL comparator & five read-only mechanism diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_2_mechanism_diag_study import (
    DiagPredVQv91CausalPolicy,
    run_episode_v92_diag,
    verify_diag_bit_identity,
)
from r20_6g_tsn.std_rl.v9_2_zerorl_tuned16_study import (
    DEFAULT_VEC_16,
    PredVQZeroRLBnBTuned16Policy,
    ZeroRLTuned16Params,
    verify_default_bit_identity,
)


def test_zerorl_tuned16_default_bit_identity_and_bounds() -> None:
    verify_default_bit_identity()
    # Clamping bounds safety check
    p_hi = ZeroRLTuned16Params.from_vec([999.0] * 16)
    p_lo = ZeroRLTuned16Params.from_vec([-999.0] * 16)
    assert p_hi.w_vq == 80.0 and p_lo.w_vq == 2.0
    assert p_lo.prot_risk_gain == 0.0 and p_lo.async_risk_throttle == 0.0
    assert ZeroRLTuned16Params.from_vec(DEFAULT_VEC_16).to_vec() == list(DEFAULT_VEC_16)


def test_diag_runner_bit_identity_and_nwtt_impairment_causality() -> None:
    s2 = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    th = s2["checkpoints_best_val"]["predvq_v9_1"]["11"]
    verify_diag_bit_identity(th)

    # Verify NW-TT callback drop strictly alters scheduler decisions while keeping byte conservation exact
    cfg = make_v4_cell_config(2_000 * MS)
    sc = SeedSplitConfig()
    p_clean = DiagPredVQv91CausalPolicy(th, arch=V91_FROZEN_ARCH, name="clean")
    p_drop = DiagPredVQv91CausalPolicy(th, arch=V91_FROZEN_ARCH, name="drop")
    r_clean, ex_clean = run_episode_v92_diag("train", 0, cfg, p_clean, sc, False, collect_calib=True)
    r_drop, ex_drop = run_episode_v92_diag("train", 0, cfg, p_drop, sc, False, cb_drop_prob=0.50, collect_calib=False)
    assert r_clean.decision_trace_sha256 != r_drop.decision_trace_sha256, "50% NW-TT callback drop should alter trace"
    assert ex_clean["shell_counts"]["posthoc_override_cnt"] == 0.0
    assert ex_clean["max_consec_miss_plc"] >= 0 and ex_clean["max_consec_miss_vis"] >= 0
    assert ex_clean["calib_acc"]["all"][9][0] > 0, "Expected protected calibration events in high-prob bin"


def test_locked_v92_audit_passes() -> None:
    from tools.audit_v9_2_mechanism_zerorl import run_audit_v92_mechanism_zerorl

    res = run_audit_v92_mechanism_zerorl()
    assert res["status"] == "PASS"
    assert res["mech_zerorl_locks"] == 5


if __name__ == "__main__":
    test_zerorl_tuned16_default_bit_identity_and_bounds()
    test_diag_runner_bit_identity_and_nwtt_impairment_causality()
    test_locked_v92_audit_passes()
    print("ALL V9.2 MECHANISM & ZERO-RL TESTS PASSED", flush=True)
