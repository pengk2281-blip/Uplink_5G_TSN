from ..mainline_marshal_capacity_recovery_v1_2 import common as previous
from ..mainline_marshal_capacity_preflight_v1.common import ROOT,BASE,read,sha,TOOLS,PYROOT

OLD=previous.OUT
CLOSED=BASE/'artifacts/mainline_marshal_capacity_toolchain_closure_v1'
OUT=BASE/'artifacts/mainline_marshal_capacity_recovery_v1_3'
PLAN=BASE/'configs/mainline_marshal_capacity_recovery_v1_3.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_CAPACITY_RECOVERY_V1_3_PROTOCOL.md'
LINK_PLAN=BASE/'configs/mainline_slsqp_native_backend_v1_1.json'


def settings():
    old=read(previous.PLAN);cfg=read(PLAN)
    for key,value in old.items():
        if key not in ('id','parent') and cfg[key]!=value:raise ValueError('original setting changed: '+key)
    assert cfg['relative_link_prefixes']==read(LINK_PLAN)['relative_link_prefixes']
    assert all(p.isascii() and (ROOT/p).is_dir() for p in cfg['relative_link_prefixes'])
    assert (ROOT/cfg['relative_link_prefixes'][0]/'crtbegin.o').is_file()
    assert (ROOT/cfg['relative_link_prefixes'][1]/'dllcrt2.o').is_file()
    return cfg
