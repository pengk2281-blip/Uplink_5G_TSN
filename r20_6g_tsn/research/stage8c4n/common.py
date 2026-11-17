from pathlib import Path
from datetime import datetime, timezone
import json
from ..stage8c4.common import ROOT, REPO, read, canonical, sha, public_scenario

OUT = ROOT/'artifacts/stage8c4n'
PRE = ROOT/'artifacts/stage8c4m'
CONFIG = ROOT/'configs/stage8c4n.json'
TRACES = ROOT/'artifacts/stage8c4h/development_V2_traces.json'

def write(name, data):
    p = OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(canonical(data)+b'\n')

def sources():
    paths = list(Path(__file__).parent.glob('*.py'))
    paths += [REPO/'rl_training/stage8c4n_learning.py', CONFIG,
              ROOT/'docs/STAGE8C4N_PROTOCOL.md']
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}

def integrity():
    entry = read(OUT/'entry.json')
    bindings = {**entry['protected'], **entry['sources']}
    repair_path = OUT/'engineering_import_repair/receipt.json'
    if repair_path.exists():
        repair = read(repair_path)
        if not repair['imports_only'] or not repair['numeric_evidence_unchanged']:
            raise ValueError('unverified import repair')
        for p, row in repair['source_bindings'].items():
            if p in entry['protected']:
                raise ValueError('repair cannot alter historical protected source')
            if sha(REPO/row['original_snapshot']) != row['original_sha']:
                raise ValueError('original source snapshot changed')
            if p in entry['sources'] and entry['sources'][p] != row['original_sha']:
                raise ValueError('repair original does not match preregistration')
            bindings[p] = row['repaired_sha']
    return [p for p, h in bindings.items()
            if sha(REPO/p) != h]

def freeze():
    if (OUT/'entry.json').exists():
        raise FileExistsError('N1 already frozen; no overwrite')
    old = read(PRE/'entry.json'); manifest = read(PRE/'evidence_manifest.json')
    protected = {**old['hashes'], **manifest['files'], **manifest['source_bindings']}
    protected.update({p.relative_to(REPO).as_posix(): sha(p) for p in PRE.rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts})
    bad = [p for p,h in protected.items() if sha(REPO/p) != h]
    if bad: raise ValueError(bad)
    c = read(CONFIG)
    traces = read(TRACES)
    selected = {s['id']:s for s in traces}
    assert set(c['train']).isdisjoint(c['validation'])
    assert set(c['train']+c['validation']) == set(selected)
    write('entry.json', dict(id='STAGE8C4N-N1-FROZEN-v1',
        utc=datetime.now(timezone.utc).isoformat(), protected=protected,
        sources=sources(), trace_sha=sha(TRACES), config=c,
        G1_G7=True, G8=False, V3_created=False, Stage8C5_allowed=False,
        held_out_semantic_access=False, training_authorization='user Stage8C-4N N2 conditional on N1',
        bounded_learning_mechanism_only=True))
    print('N1 frozen; protected files', len(protected), flush=True)

if __name__ == '__main__': freeze()
