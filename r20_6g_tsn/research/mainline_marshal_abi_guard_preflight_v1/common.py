from ..mainline_marshal_capacity_preflight_v1.common import ROOT,BASE,PYROOT,TOOLS,read,sha

PARENT=BASE/'artifacts/mainline_marshal_abi_audit_v1'
OUT=BASE/'artifacts/mainline_marshal_abi_guard_preflight_v1'
PLAN=BASE/'configs/mainline_marshal_abi_guard_preflight_v1.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_ABI_GUARD_PREFLIGHT_V1_PROTOCOL.md'
SOURCES=BASE/'research_runtime/cpython_3_10_20_binding_source_v1'


def settings():
    old=read(BASE/'configs/mainline_marshal_capacity_recovery_v1_3.json');cfg=read(PLAN)
    for key,value in old.items():
        if key not in ('id','parent') and cfg[key]!=value:raise ValueError('frozen setting changed: '+key)
    assert cfg['added_compiler_defines']==['MS_WIN64'] and cfg['abi_dimensions']==17
    return cfg
