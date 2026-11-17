from ..stage8c4h.common import ROOT, REPO, read, restore, encode, canonical, sha, stats, V2
import json
PRE = ROOT/'artifacts/stage8c4h'
OUT = ROOT/'artifacts/stage8c4i'

def write(name, data):
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def changes():
    return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]

def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('preregistration frozen')
    h=dict(read(PRE/'entry.json')['hashes']);seal=read(PRE/'evidence_manifest.json')
    h.update(seal['files']);h.update(seal['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:h[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,v in h.items() if sha(REPO/p)!=v]
    if bad:raise ValueError(bad)
    write('entry.json',dict(hashes=h,protocol_sha=sha(ROOT/'docs/STAGE8C4I_PROTOCOL.md'),
        V2_sha=sha(V2),V2_trace_sha=sha(PRE/'development_V2_traces.json'),
        policy_updates=0,certification_semantic_access=False))
    print('4I preregistered; historical files protected',len(h),flush=True)

if __name__=='__main__':freeze()
