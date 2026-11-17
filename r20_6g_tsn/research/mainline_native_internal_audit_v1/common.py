from pathlib import Path
from ..mainline_signed_risk_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,settings
OUT=BASE/'artifacts/mainline_native_internal_audit_v1'
PARENT=BASE/'artifacts/mainline_baseline_cache_trial_v1'
NATIVE=BASE/'artifacts/mainline_slsqp_native_backend_v1_1'
PLAN=BASE/'configs/mainline_native_internal_audit_v1.json'
PROTO=BASE/'docs/MAINLINE_NATIVE_INTERNAL_AUDIT_V1_PROTOCOL.md'
TOOLS=BASE/'research_runtime/winlibs_16_2_0_ucrt_r2'
STAGES={1:'LSI',2:'QR',3:'TRSM',4:'H_transform',5:'LDP',6:'NNLS',7:'H12'}

def freeze():
    if OUT.exists():raise FileExistsError('one diagnostic; no overwrite/retry')
    p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    if not read(PARENT/'signed_review.json')['passed']:raise PermissionError('reviewed parent required')
    files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.*'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='DATA_FREE_NATIVE_DIAGNOSTIC',scientific_settings=settings(),authorization='2026-10-11用户：继续',
        research_solver_calls=0,old_trial_resumed=False)
    write_at(OUT,'entry.json',e);return e
