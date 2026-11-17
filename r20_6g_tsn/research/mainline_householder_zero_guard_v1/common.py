from pathlib import Path
from ..mainline_householder_block_v1.common import ROOT,BASE,NATIVE,TOOLS,read,sha,verify,write_at,save_at,seal,settings
PARENT=BASE/'artifacts/mainline_householder_block_v1'
AUDIT=BASE/'artifacts/mainline_native_internal_audit_v1'
OUT=BASE/'artifacts/mainline_householder_zero_guard_v1'
PLAN=BASE/'configs/mainline_householder_zero_guard_v1.json'
PROTO=BASE/'docs/MAINLINE_HOUSEHOLDER_ZERO_GUARD_V1_PROTOCOL.md'

def freeze():
    if OUT.exists():raise FileExistsError('one guarded block; no overwrite/retry')
    p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    assert read(PARENT/'review.json')['passed']
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.*'))]
    e=dict(bindings={**m['bindings'],**{v.relative_to(ROOT).as_posix():sha(v) for v in files}},external=m['external'],
        stage='DATA_FREE_GUARDED_ZERO_TAIL',scientific_settings=settings(),authorization='2026-10-11用户：继续',
        research_solver_calls=0,old_trials_resumed=False)
    write_at(OUT,'entry.json',e);return e
