from pathlib import Path
from ..mainline_binding_guard_repair_v1_1.common import ROOT, BASE, read, sha, verify, write_at, save_at, deadline, settings, cells

PLAN=BASE/'configs/mainline_native_guidance_adapter_v1.json'
PROTO=BASE/'docs/MAINLINE_NATIVE_GUIDANCE_ADAPTER_V1_PROTOCOL.md'
PREP=BASE/'artifacts/mainline_native_guidance_preflight_v1'
RUN=BASE/'artifacts/mainline_native_guidance_trial_v1'

def freeze():
    if PREP.exists() or RUN.exists():raise FileExistsError('independent one attempt; no overwrite')
    cfg=read(PLAN);bindings={};external={};parents=[]
    for name in cfg['parents']:
        p=ROOT/name;m=read(p);verify(m['bindings'],m['external'])
        for dst,src in ((bindings,m['bindings']),(external,m['external'])):
            for key,value in src.items():
                if key in dst and dst[key]!=value:raise ValueError('parent binding conflict: '+key)
                dst[key]=value
        parents.append(p)
    assert read(parents[0].parent/'decision.json')['status']=='SYNTHETIC_BACKEND_PREFLIGHT_PASSED'
    for p in [PLAN,PROTO,*parents,*sorted(Path(__file__).parent.glob('*.py'))]:bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    value=dict(bindings=bindings,external=external,stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings())
    write_at(PREP,'entry.json',value);return cfg,value

def seal(out,entry):
    files=sorted(p for p in out.rglob('*') if p.is_file())
    write_at(out,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))

def manifest(out,entry,name):
    files=sorted(p for p in out.rglob('*') if p.is_file())
    write_at(out,name,dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external']))
