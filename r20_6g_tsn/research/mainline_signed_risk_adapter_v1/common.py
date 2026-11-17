from pathlib import Path
from ..mainline_native_guidance_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal,manifest,settings,cells
PLAN=BASE/'configs/mainline_signed_risk_adapter_v1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_RISK_ADAPTER_V1_PROTOCOL.md'
OUT=BASE/'artifacts/mainline_signed_risk_adapter_v1'
RUN=BASE/'artifacts/mainline_signed_risk_trial_v1'

def freeze():
    if OUT.exists() or RUN.exists():raise FileExistsError('independent preflight only; no overwrite')
    cfg=read(PLAN);p=ROOT/cfg['parent'];m=read(p);verify(m['bindings'],m['external'])
    paths=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings())
    write_at(OUT,'entry.json',e);return e

def check_limits(end):
    import os
    from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
    c=read(PLAN);deadline(end)
    if working_set(os.getpid())>c['worker_memory_bytes']:raise MemoryError('preflight memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['preflight_output_bytes']:raise MemoryError('preflight output cap')
