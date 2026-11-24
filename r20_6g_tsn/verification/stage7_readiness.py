"""Full G7 live binding, including numerical baselines outside migration dir."""
from ..check_migration import load_stage_status, verified_gate
from .stage7_freeze import verify_freeze
from .stage7_integrity import protection_review


def verified_stage7():
    return (all(verified_gate(i,load_stage_status()) for i in range(1,8))
            and verify_freeze()['passed'] and protection_review()['passed'])
