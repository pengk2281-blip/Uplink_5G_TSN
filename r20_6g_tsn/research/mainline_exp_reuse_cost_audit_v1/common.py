import os
from pathlib import Path
from time import monotonic
from ..mainline_zero_guard_cost_audit_v1.common import ROOT,BASE,read,sha,working_set

OUT=BASE/'artifacts/mainline_exp_reuse_cost_audit_v1'
RUN=BASE/'artifacts/mainline_exp_reuse_trial_v1_1'
PLAN=BASE/'configs/mainline_exp_reuse_cost_audit_v1.json'
PROTO=BASE/'docs/MAINLINE_EXP_REUSE_COST_AUDIT_V1_PROTOCOL.md'


def check(end):
    if monotonic()>=end:raise TimeoutError('fixed readonly audit budget')
    cfg=read(PLAN)
    if working_set(os.getpid())>cfg['memory_bytes']:raise MemoryError('audit memory cap')
    if OUT.exists() and sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['output_bytes']:
        raise MemoryError('audit output cap')


def verify(entry,end):
    for path,value in entry['bindings'].items():
        check(end)
        if sha(ROOT/path)!=value:raise ValueError('workspace binding changed: '+path)
    for path,value in entry['external'].items():
        check(end)
        if sha(Path(path))!=value:raise ValueError('external binding changed: '+path)


def write(name,value):
    import json
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def events(cell):
    import json
    raw=(RUN/'telemetry'/(cell+'.jsonl')).read_bytes()
    if not raw.endswith(b'\n'):raise ValueError('reviewed complete journal tail required')
    return [json.loads(v) for v in raw.splitlines()]


def seal(entry):
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))

_raw_read=read
REVIEW=BASE/'artifacts/mainline_exp_reuse_plan_review_v1'
PARENT=BASE/'artifacts/mainline_exp_reuse_adapter_v1_1/delivery_manifest.json'
def read(path):
    p=Path(path)
    if p.parent==RUN and p.name in ('decision.json','exp_review.json','telemetry_review.json','stop_arithmetic.json'):
        p=REVIEW/p.name
    return _raw_read(p)
