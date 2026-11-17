from pathlib import Path
import json
from r20_6g_tsn.research.stage8c4e.common import ROOT,REPO,DEV,read,restore,encode,canonical,sha,stats
PRE=ROOT/'artifacts/stage8c4e'
OLD=ROOT/'artifacts/stage8c4_analysis'
OUT=ROOT/'artifacts/stage8c4f'

def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def changes():
    return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]

def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('4F preregistration already frozen')
    h=dict(read(PRE/'entry.json')['hashes']);seal=read(PRE/'evidence_manifest.json')
    h.update(seal['files']);h.update(seal['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:h[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,v in h.items() if sha(REPO/p)!=v]
    if bad:raise ValueError(bad)
    write('entry.json',dict(hashes=h,protocol_sha=sha(ROOT/'docs/STAGE8C4F_PROTOCOL.md'),
        policy_updates=0,certification_semantic_access=False,supervised_only=True))
    print('Frozen historical files:',len(h),flush=True)

if __name__=='__main__':freeze()
