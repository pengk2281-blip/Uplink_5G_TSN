import json
import os
from pathlib import Path
from time import monotonic
from ..mainline_zero_guard_cost_audit_v1.common import ROOT,BASE,read,sha
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set

OUT=BASE/'artifacts/mainline_marshal_capacity_preflight_v1'
PARENT=BASE/'artifacts/mainline_binding_serialization_audit_v1'
PLAN=BASE/'configs/mainline_marshal_capacity_preflight_v1.json'
PROTO=BASE/'docs/MAINLINE_MARSHAL_CAPACITY_PREFLIGHT_V1_PROTOCOL.md'
PYROOT=Path(__import__('sys').base_prefix)
TOOLS=BASE/'research_runtime/winlibs_16_2_0_ucrt_r2/mingw64'


def check(end):
    if monotonic()>=end:raise TimeoutError('fixed capacity preflight budget')
    cfg=read(PLAN)
    if working_set(os.getpid())>cfg['memory_bytes']:raise MemoryError('memory budget')
    if OUT.exists() and sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['output_bytes']:
        raise MemoryError('output budget')


def verify(entry,end):
    for path,value in entry['bindings'].items():
        check(end)
        if sha(ROOT/path)!=value:raise ValueError('binding changed: '+path)
    for path,value in entry['external'].items():
        check(end)
        if sha(Path(path))!=value:raise ValueError('external binding changed: '+path)


def write(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def seal(entry,name):
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write(name,dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
