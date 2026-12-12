"""Unit tests for v9.3 Hou-Borkar-Kumar LDF / HARQ-Aware LDF & 10x Feasibility-First Zero-RL B&B."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.v9_3_ldf_and_highbudget_zerorl_study import (
    DEFAULT_LDF6,
    HARQAwareLDFPolicy,
    HARQLDF6Params,
    StandardLDFPolicy,
)


def test_ldf_policies_determinism_and_contract_only() -> None:
    cfg = make_v4_cell_config(2_000 * MS)
    sc = SeedSplitConfig()
    for mk in (
        lambda: StandardLDFPolicy(name="std_ldf"),
        lambda: HARQAwareLDFPolicy(strict_protected_first=True, name="harq_ldf_strict"),
        lambda: HARQAwareLDFPolicy(strict_protected_first=False, params=DEFAULT_LDF6, name="harq_ldf_tuned"),
    ):
        r1 = run_episode("train", 0, cfg, mk(), sc, False)
        r2 = run_episode("train", 0, cfg, mk(), sc, False)
        assert r1.decision_trace_sha256 == r2.decision_trace_sha256, f"Non-deterministic trace for {r1.policy_name}"
        assert 0.0 <= r1.class_timely_rate["async_event"] <= 1.0
        assert r1.total_messages > 0
    # Verify bounds clamping on HARQLDF6Params
    p_hi = HARQLDF6Params.from_vec([999.0] * 6)
    p_lo = HARQLDF6Params.from_vec([-999.0] * 6)
    assert p_hi.w_vq == 80.0 and p_lo.w_vq == 2.0
    assert p_lo.prot_risk_gain == 0.0 and p_lo.async_risk_throttle == 0.0


def test_locked_v93_audit_passes() -> None:
    from tools.audit_v9_3_ldf_highbudget import V93_LOCK_PATH, run_audit_v93_ldf_highbudget

    if V93_LOCK_PATH.exists():
        res = run_audit_v93_ldf_highbudget()
        assert res["status"] == "PASS"
        full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
        assert res["v93_locks"] == (4 if full_repo else 3)


if __name__ == "__main__":
    test_ldf_policies_determinism_and_contract_only()
    test_locked_v93_audit_passes()
    print("ALL V9.3 LDF & HIGH-BUDGET ZERO-RL TESTS PASSED", flush=True)
