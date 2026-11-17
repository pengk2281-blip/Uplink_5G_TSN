from pathlib import Path
import json
from r20_6g_tsn.research.stage8c4_analysis.common import (ROOT, REPO, OLD, DEV,
    read, restore, encode, canonical, sha, stats)

PRE = ROOT/'artifacts/stage8c4_analysis'
OUT = ROOT/'artifacts/stage8c4e'

def write(name, data):
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def freeze():
    if (OUT/'entry.json').exists(): raise FileExistsError('4E entry already frozen')
    hashes=dict(read(PRE/'entry.json')['hashes'])
    seal=read(PRE/'evidence_manifest.json')
    hashes.update(seal['files']); hashes.update(seal['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:hashes[p.relative_to(REPO).as_posix()]=sha(p)
    changed=[p for p,h in hashes.items() if sha(REPO/p)!=h]
    if changed: raise ValueError(changed)
    protocol=ROOT/'docs/STAGE8C4E_PROTOCOL.md'
    write('entry.json',dict(hashes=hashes,protocol_sha=sha(protocol),policy_updates=0,
        certification_semantic_access=False,offline_diagnostic_noise_tapes=4,
        additional_policy_seeds=0,additional_policy_episodes=0))
    print('Frozen historical files:',len(hashes),flush=True)

def changes():
    return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]

if __name__=='__main__':freeze()
