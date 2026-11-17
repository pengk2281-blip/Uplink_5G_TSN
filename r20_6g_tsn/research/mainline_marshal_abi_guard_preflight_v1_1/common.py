from ..mainline_marshal_abi_guard_preflight_v1.common import ROOT,BASE,PYROOT,TOOLS,read,sha

OLD=BASE/'artifacts/mainline_marshal_abi_guard_preflight_v1'
CLOSED=BASE/'artifacts/mainline_marshal_abi_guard_setup_closure_v1'
OUT=BASE/'artifacts/mainline_marshal_abi_guard_preflight_v1_1'
PLAN=BASE/'configs/mainline_marshal_abi_guard_preflight_v1_1.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_ABI_GUARD_PREFLIGHT_V1_1_PROTOCOL.md'


def settings():
    old=read(BASE/'configs/mainline_marshal_abi_guard_preflight_v1.json');cfg=read(PLAN)
    for key,value in old.items():
        if key not in ('id','parent') and cfg[key]!=value:raise ValueError('frozen setting changed: '+key)
    assert cfg['new_compiler_attempts']==0 and cfg['reuse_sealed_binary']
    return cfg
