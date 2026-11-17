from ..stage8c4l.common import ROOT, REPO, read, restore, encode, canonical, sha, stats
import json
PRE = ROOT/'artifacts/stage8c4l'
OUT = ROOT/'artifacts/stage8c4m'
PROTOCOL = ROOT/'docs/STAGE8C4M_PROTOCOL.md'

def write(name, data):
    p=OUT/name; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(encode(data), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def changes():
    return [p for p,h in read(OUT/'entry.json')['hashes'].items() if sha(REPO/p)!=h]

def freeze():
    from .grid import build
    if (OUT/'entry.json').exists(): raise FileExistsError('4M already preregistered')
    h=dict(read(PRE/'entry.json')['hashes']); m=read(PRE/'evidence_manifest.json')
    h.update(m['files']); h.update(m['source_bindings'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts: h[p.relative_to(REPO).as_posix()]=sha(p)
    bad=[p for p,v in h.items() if sha(REPO/p)!=v]
    if bad: raise ValueError(bad)
    write('grid.json', build())
    sources={p.relative_to(REPO).as_posix():sha(p) for p in Path(__file__).parent.glob('*.py')}
    write('entry.json', dict(hashes=h, protocol_sha=sha(PROTOCOL),grid_sha=sha(OUT/'grid.json'),
        preregistered_sources=sources, CRN=[0,1,2], controllers=['C0','C1','C2W','C2E','H'],
        primary_threshold='1/1000', OT_loss_limit='1/100', direction_CRN=3,
        repeated_configurations=2, policy_updates=0,certification_access=False,V3_created=False))
    print('4M registered; protected',len(h),flush=True)

from pathlib import Path
if __name__=='__main__': freeze()
