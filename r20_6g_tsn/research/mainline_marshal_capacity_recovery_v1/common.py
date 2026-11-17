from pathlib import Path
from ..mainline_marshal_capacity_preflight_v1 import common as inherited
from ..mainline_marshal_capacity_preflight_v1.common import ROOT,BASE,read,sha,PYROOT,TOOLS

OLD=BASE/'artifacts/mainline_marshal_capacity_preflight_v1'
CLOSED=BASE/'artifacts/mainline_marshal_capacity_setup_closure_v1'
OUT=BASE/'artifacts/mainline_marshal_capacity_recovery_v1'
SOURCES=BASE/'research_runtime/cpython_3_10_20_binding_source_v1'
PLAN=BASE/'configs/mainline_marshal_capacity_recovery_v1.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_CAPACITY_RECOVERY_V1_PROTOCOL.md'


def assert_settings():
    original=read(inherited.PLAN);new=read(PLAN)
    for key,value in original.items():
        if key not in ('id','parent') and new[key]!=value:raise ValueError('original frozen setting changed: '+key)
    assert new['overflow_control_bytes']==original['capacity_bytes']+17
    return new
