from datetime import datetime, timezone
from pathlib import Path
from ..stage8c4.common import ROOT, REPO, read, canonical, encode, sha, public_scenario
from ..stage8_final_rl.common import integrity as final_integrity

OUT = ROOT/'artifacts/stage8_gated'
CONFIG = ROOT/'configs/stage8_gated.json'
OLD = ROOT/'artifacts/stage8c4j'
ARCHIVE = ROOT/'artifacts/stage8c4k'

def write(name, data):
    p=OUT/name; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(canonical(data)+b'\n')

def configurations():
    regions={r['id']:r['region'] for r in read(OLD/'feasibility.json')['rows']}
    return [dict(s,region=regions[s['id']]) for s in read(OLD/'grid.json') if regions[s['id']]!='I']

def integrity():
    e=read(OUT/'entry.json')
    bindings={**e['protected'],**e['source_bindings']}
    receipt=OUT/'RFR_reporting_repair/receipt.json'
    if receipt.exists():
        r=read(receipt);assert r['scientific_thresholds_unchanged'] and r['candidate_sets_unchanged'] and r['policy_updates']==0
        for path,row in r['source_bindings'].items():
            assert path not in e['protected'] and bindings[path]==row['original_sha']
            assert sha(REPO/row['original_snapshot'])==row['original_sha']
            bindings[path]=row['repaired_sha']
    return [p for p,h in bindings.items() if sha(REPO/p)!=h]

def freeze():
    if (OUT/'entry.json').exists(): raise FileExistsError('Gated preregistration already exists')
    assert not final_integrity()
    last=read(ROOT/'artifacts/stage8_final_rl/evidence_manifest.json')
    assert all(sha(REPO/p)==h for p,h in {**last['files'],**last['source_bindings']}.items())
    protected=dict(read(ROOT/'artifacts/stage8_final_rl/entry.json')['protected'])
    protected.update(last['files']); protected.update(last['source_bindings'])
    for p in (ROOT/'artifacts/stage8_final_rl').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts: protected[p.relative_to(REPO).as_posix()]=sha(p)
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,ROOT/'docs/STAGE8_GATED_PROTOCOL.md']
    write('entry.json',dict(id='STAGE8C-GATED-LAST-AUDIT-v1',utc=datetime.now(timezone.utc).isoformat(),
        protected=protected,source_bindings={p.relative_to(REPO).as_posix():sha(p) for p in paths},
        config=read(CONFIG),config_ids=[s['id'] for s in configurations()],
        prior_NoGo_preserved=True,post_NoGo_hypothesis=True,policy_updates=0,
        held_out_semantic_access=False,G8=False,V3_created=False))
    print('Gated frozen:',len(protected),'historical bindings; 16 F/B configurations',flush=True)
