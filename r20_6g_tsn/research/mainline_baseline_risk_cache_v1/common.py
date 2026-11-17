from pathlib import Path
from ..mainline_signed_risk_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,settings,deadline,seal,cells
OUT=BASE/'artifacts/mainline_baseline_risk_cache_preflight_v1'
PLAN=BASE/'configs/mainline_baseline_risk_cache_v1.json'
PROTO=BASE/'docs/MAINLINE_BASELINE_RISK_CACHE_V1_PROTOCOL.md'
AUDIT=BASE/'artifacts/mainline_seed19_cost_audit_v1'
SIGNED=BASE/'artifacts/mainline_signed_risk_trial_v1'
INTERIOR=BASE/'artifacts/mainline_interior_guard_trial_v1'
BOUND=BASE/'artifacts/mainline_boundary_attribution_v1'

def freeze():
    if OUT.exists():raise FileExistsError('one preflight; no overwrite/retry')
    p=AUDIT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    if not read(AUDIT/'review.json')['passed']:raise PermissionError('reviewed audit required')
    files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='NO_RESEARCH_SOLVER_PREFLIGHT',scientific_settings=settings(),authorization='2026-10-11用户：继续')
    write_at(OUT,'entry.json',e);return e

def resources(end):
    import os
    from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
    c=read(PLAN);deadline(end)
    if working_set(os.getpid())>c['worker_memory_bytes']:raise MemoryError('fixed memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['preflight_output_bytes']:raise MemoryError('fixed output cap')

def points():
    return [(SIGNED,c) for c in cells()]+[(INTERIOR,c) for c in read(INTERIOR/'execution.json')['completed']]
