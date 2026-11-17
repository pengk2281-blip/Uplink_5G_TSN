from r20_6g_tsn.research.stage8c4g.common import ROOT,REPO,DEV,OLD,read,restore,encode,canonical,sha,stats
import json
PRE=ROOT/'artifacts/stage8c4g'
OUT=ROOT/'artifacts/stage8c4h'
V2=ROOT/'configs/STAGE8C4F_PROSPECTIVE_DEV_V2_FINAL.json'

def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def changes():return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]

def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('4H preregistration already frozen')
    h=dict(read(PRE/'entry.json')['hashes']);seal=read(PRE/'evidence_manifest.json');h.update(seal['files']);h.update(seal['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:h[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,v in h.items() if sha(REPO/p)!=v]
    if bad:raise ValueError(bad)
    write('entry.json',dict(hashes=h,protocol_sha=sha(ROOT/'docs/STAGE8C4H_PROTOCOL.md'),V2_config_sha=sha(V2),policy_updates=0,
        certification_semantic_access=False,V2_generation_explicitly_authorized=True,C_O2_explicitly_selected=True))
    paths=[ROOT/'research/stage8c4g/exact.py',ROOT/'structured_rl/optimized_opportunity.py',ROOT/'docs/OPTIMIZED_EXACT_O_FROZEN_CONTRACT.md',ROOT/'configs/stage8c3c.json']
    write('optimized_O_freeze.json',dict(id='C-O2-OFFICIAL-4H-v1',bindings={p.relative_to(REPO).as_posix():sha(p) for p in paths},
        depth=4,math='identical Fraction coordinates',policy_training_authorized=False,V2_generation_authorized=True))
    print('4H protected:',len(h),flush=True)

if __name__=='__main__':freeze()
