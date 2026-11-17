from ..stage8c4j.common import ROOT,REPO,read,restore,encode,canonical,sha,stats
import json
PRE=ROOT/'artifacts/stage8c4j'
OUT=ROOT/'artifacts/stage8c4k'
PROTOCOL=ROOT/'docs/STAGE8C4K_PROTOCOL.md'
def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def changes():return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]
def strict_configs():
    ids={r['scenario'] for r in read(PRE/'fnt_definition_review.json')['rows'] if r['strict_SLA_FNT']}
    return [s for s in read(PRE/'grid.json') if s['id'] in ids]
def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('4K already registered')
    h=dict(read(PRE/'entry.json')['hashes']);m=read(PRE/'evidence_manifest.json')
    h.update(m['files']);h.update(m['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:h[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,v in h.items() if sha(REPO/p)!=v]
    if bad:raise ValueError(bad)
    write('entry.json',dict(hashes=h,protocol_sha=sha(PROTOCOL),
        derivation_sha=sha(ROOT/'docs/STAGE8C4K_SENSITIVITY_DERIVATION.md'),
        config_ids=[s['id'] for s in strict_configs()],CRN=[0,1,2],sample_probability='1/8',
        policy_updates=0,certification_access=False,V3_created=False))
    print('4K preregistered; protected',len(h),flush=True)
if __name__=='__main__':freeze()
