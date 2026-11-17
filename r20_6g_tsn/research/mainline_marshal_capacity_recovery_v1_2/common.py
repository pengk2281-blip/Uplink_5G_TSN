from pathlib import Path
from ..mainline_marshal_capacity_recovery_v1_1 import common as previous
from ..mainline_marshal_capacity_preflight_v1.common import ROOT,BASE,read,sha,TOOLS,PYROOT

OLD=previous.OUT
CLOSED=BASE/'artifacts/mainline_marshal_capacity_link_closure_v1'
OUT=BASE/'artifacts/mainline_marshal_capacity_recovery_v1_2'
PLAN=BASE/'configs/mainline_marshal_capacity_recovery_v1_2.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_CAPACITY_RECOVERY_V1_2_PROTOCOL.md'


def settings():
    old=read(previous.PLAN);cfg=read(PLAN)
    for key,value in old.items():
        if key not in ('id','parent') and cfg[key]!=value:raise ValueError('original setting changed: '+key)
    return cfg
