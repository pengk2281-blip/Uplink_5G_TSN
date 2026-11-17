from pathlib import Path
from ..mainline_native_internal_audit_v1.common import ROOT,BASE,NATIVE,TOOLS,read,sha,verify,write_at,save_at,seal,settings
PARENT=BASE/'artifacts/mainline_native_internal_audit_v1'
OUT=BASE/'artifacts/mainline_householder_block_v1'
PLAN=BASE/'configs/mainline_householder_block_v1.json'
PROTO=BASE/'docs/MAINLINE_HOUSEHOLDER_BLOCK_V1_PROTOCOL.md'

def freeze():
    if OUT.exists():raise FileExistsError('one data-free implementation; no overwrite/retry')
    p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    d=read(PARENT/'decision.json')
    if not d['synthetic_QR_hotspot_supported'] or d['selected_compute_block']!='Householder multi-vector application':
        raise PermissionError('registered hotspot gate did not pass')
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.*'))]
    e=dict(bindings={**m['bindings'],**{v.relative_to(ROOT).as_posix():sha(v) for v in files}},external=m['external'],
        stage='DATA_FREE_HOUSEHOLDER_BLOCK',research_solver_calls=0,old_trials_resumed=False,
        scientific_settings=settings(),authorization='2026-10-11用户：继续')
    write_at(OUT,'entry.json',e);return e
