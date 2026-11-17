from ..stage8c4i.common import ROOT,REPO,read,restore,encode,canonical,sha,stats,V2
import json
PRE=ROOT/'artifacts/stage8c4i'
OUT=ROOT/'artifacts/stage8c4j'

def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def changes():return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]
def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('4J already frozen')
    h=dict(read(PRE/'entry.json')['hashes']);s=read(PRE/'evidence_manifest.json')
    h.update(s['files']);h.update(s['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:h[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,v in h.items() if sha(REPO/p)!=v]
    if bad:raise ValueError(bad)
    write('entry.json',dict(hashes=h,protocol_sha=sha(ROOT/'docs/STAGE8C4J_PROTOCOL.md'),
        policy_updates=0,certification_access=False,V3_created=False))
    print('4J registered; protected',len(h),flush=True)
if __name__=='__main__':freeze()
