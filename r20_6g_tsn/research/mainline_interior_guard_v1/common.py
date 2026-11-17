from pathlib import Path
from ..mainline_signed_risk_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,save_at,settings,deadline,seal
OUT=BASE/'artifacts/mainline_interior_guard_preflight_v1'
PLAN=BASE/'configs/mainline_interior_guard_v1.json'
PROTO=BASE/'docs/MAINLINE_INTERIOR_GUARD_V1_PROTOCOL.md'
DIAG=BASE/'artifacts/mainline_signed_action_diagnostic_v1'
FORTRAN=BASE/'artifacts/mainline_slsqp_native_backend_v1_1/slsqp_batched.f'

def freeze():
    if OUT.exists():raise FileExistsError('one preflight; no overwrite/retry')
    p=RUN/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    d=read(DIAG/'delivery_manifest.json')
    for group in ('input_bindings','output_bindings'):
        for k,h in d[group].items():
            if sha(ROOT/k)!=h:raise ValueError('diagnostic binding changed: '+k)
    if not read(DIAG/'review.json')['passed']:raise PermissionError('diagnostic not reviewed')
    paths=[p,DIAG/'delivery_manifest.json',PLAN,PROTO,FORTRAN,*sorted(Path(__file__).parent.glob('*.py'))]
    bindings=dict(m['bindings'])
    for group in ('input_bindings','output_bindings'):
        for k,h in d[group].items():
            if k in bindings and bindings[k]!=h:raise ValueError('conflicting inherited binding')
            bindings[k]=h
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    e=dict(bindings=bindings,external=m['external'],stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings(),
        authorization='2026-10-10用户：继续定位问题然后修复',research_attempt_registered=False)
    write_at(OUT,'entry.json',e);return e

def resources(end):
    import os
    from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
    c=read(PLAN);deadline(end)
    if working_set(os.getpid())>c['worker_memory_bytes']:raise MemoryError('fixed preflight memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['preflight_output_bytes']:raise MemoryError('fixed preflight output cap')
