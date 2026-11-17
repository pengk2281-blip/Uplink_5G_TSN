from pathlib import Path
from ..mainline_marshal_capacity_recovery_v1 import common as earlier
from ..mainline_marshal_capacity_preflight_v1 import common as io
from ..mainline_marshal_capacity_preflight_v1.common import ROOT,BASE,read,sha

OLD=earlier.OUT
CLOSED=BASE/'artifacts/mainline_marshal_capacity_generator_closure_v1'
OUT=BASE/'artifacts/mainline_marshal_capacity_recovery_v1_1'
PLAN=BASE/'configs/mainline_marshal_capacity_recovery_v1_1.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_CAPACITY_RECOVERY_V1_1_PROTOCOL.md'


def settings():
    previous=read(earlier.PLAN);current=read(PLAN)
    for key,value in previous.items():
        if key not in ('id','parent') and current[key]!=value:
            raise ValueError('frozen setting changed: '+key)
    return current
