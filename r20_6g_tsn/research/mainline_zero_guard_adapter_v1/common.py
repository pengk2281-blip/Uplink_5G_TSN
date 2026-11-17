from pathlib import Path
from ..mainline_householder_zero_guard_v1.common import ROOT,BASE,TOOLS,NATIVE,read,sha,verify,write_at,save_at,seal,settings
from ..mainline_native_guidance_adapter_v1.common import deadline,manifest,cells

PARENT=BASE/'artifacts/mainline_householder_zero_guard_v1'
OUT=BASE/'artifacts/mainline_zero_guard_adapter_v1'
PLAN=BASE/'configs/mainline_zero_guard_adapter_v1.json'
PROTO=BASE/'docs/MAINLINE_ZERO_GUARD_ADAPTER_V1_PROTOCOL.md'
PROXY_PATH='r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'

def freeze():
    if OUT.exists():raise FileExistsError('one synthetic integration registration; no overwrite/retry')
    cfg=read(PLAN);p=PARENT/'delivery_manifest.json';m=read(p)
    verify(m['bindings'],m['external'])
    d=read(PARENT/'decision.json')
    if d['status']!='ZERO_GUARD_PREFLIGHT_PASSED' or not d['synthetic_cost_benefit']:
        raise PermissionError('reviewed numerical, ABI and fixed-cost parent required')
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py')),Path(__file__).parent/'launch_note.json']
    e=dict(bindings={**m['bindings'],**{v.relative_to(ROOT).as_posix():sha(v) for v in files}},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings(),authorization='2026-10-11用户：继续',
        research_registered=False,old_trials_resumed=False)
    write_at(OUT,'entry.json',e);return cfg,e

def limits(end):
    import os
    from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
    c=read(PLAN);deadline(end)
    if working_set(os.getpid())>c['worker_memory_bytes']:raise MemoryError('synthetic integration memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['preflight_output_bytes']:
        raise MemoryError('synthetic integration output cap')
