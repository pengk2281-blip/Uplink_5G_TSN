from ..mainline_marshal_capacity_recovery_v1_3 import common as previous
from ..mainline_marshal_capacity_preflight_v1.common import ROOT,BASE,read,sha

OLD=previous.OUT
OUT=BASE/'artifacts/mainline_marshal_capacity_failure_audit_v1'
PLAN=BASE/'configs/mainline_marshal_capacity_failure_audit_v1.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_CAPACITY_FAILURE_AUDIT_V1_PROTOCOL.md'


def values():
    integers=[2**31,-2**31-1,2**155,-2**180]
    return [('original_long_integers',integers),*[(name,value) for name,value in zip(
        ['positive_31','negative_31','positive_155','negative_180'],integers)]]
